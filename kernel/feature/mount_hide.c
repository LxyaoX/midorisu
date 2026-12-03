#include <linux/version.h>
#include <linux/compiler.h>
#include <linux/cred.h>
#include <linux/dcache.h>
#include <linux/err.h>
#include <linux/fs.h>
#include <linux/gfp.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/mount.h>
#include <linux/mutex.h>
#include <linux/path.h>
#include <linux/printk.h>
#include <linux/rcupdate.h>
#include <linux/rwsem.h>
#include <linux/seq_file.h>
#include <linux/string.h>
#include <linux/types.h>

#include "feature/mount_hide.h"
#include "feature/kernel_umount.h"
#include "hook/patch_memory.h"
#include "infra/symbol_resolver.h"
#include "policy/allowlist.h"
#include "policy/feature.h"
#include "klog.h" // IWYU pragma: keep

/*
 * Mount view hiding.
 *
 * Two mount-based root probes are defeated here:
 *   1. an isolated process holding AID_READPROC reads every peer's
 *      /proc/<pid>/{mountinfo,mounts,mountstats} and looks for module markers or
 *      for a differential between propagation classes;
 *   2. an Android 17 zygote_next native child reads its own mountinfo out of
 *      init's global namespace, where module mounts are still present.
 *
 * Unmounting cannot cover case 2 (the namespace is shared), so instead the
 * record-emitting 'show' callback of the three mount files is wrapped and
 * records are filtered out of the rendered output. The decision is keyed on the
 * reader, never on the target pid, so every view a reader can open loses the
 * same records and a differential probe cannot fire. procfs reports st_size == 0
 * for these files, so dropping records leaves no size tell either.
 *
 * Three matchers, all evaluated on the record the original show just rendered:
 *   (a) module marker anywhere in the line - catches the mount-root field and
 *       overlay lowerdir, both of which the probes parse;
 *   (b) the registered umount list, which covers /proc/pid/mounts and
 *       /proc/pid/mountstats: their format omits the root field, so a bind mount
 *       of /adb/modules/... shows no marker at all and only the mountpoint
 *       remains as evidence;
 *   (c) the mount's real root dentry path under /data/adb, which is
 *       format-independent and still works when kernel_umount is disabled and the
 *       umount list is therefore empty.
 *
 * The filter deliberately does not check ksu_module_mounted: modules may be
 * mounted outside KernelSU (NeoZygisk), so that flag says nothing about whether
 * an isolated view holds module records. Over-hiding is avoided instead - only
 * records that match one of the three matchers are removed.
 *
 * feature/kernel_umount.c keeps handling classic private-namespace apps; this
 * filter is complementary and the two share the isolated-uid definition.
 */

/*
 * View of the kernel's `struct proc_mounts` (fs/mount.h, private header).
 *
 * Only ns/root/show are touched, and their order and types are stable across
 * every GKI target of this fork (5.10 - 6.18). The struct is never allocated
 * here and never indexed past ->show. The tail is omitted on purpose: it embeds
 * `struct mount` by value, which is __randomize_layout and kernel-private.
 */
struct ksu_proc_mounts {
    struct mnt_namespace *ns;
    struct path root;
    int (*show)(struct seq_file *, struct vfsmount *);
    /* kernel-private tail intentionally omitted - see comment above */
};

typedef int (*ksu_proc_open_fn)(struct inode *, struct file *);
typedef int (*ksu_show_fn)(struct seq_file *, struct vfsmount *);

static DEFINE_MUTEX(ksu_mount_hide_mutex);
static bool ksu_mount_hide_enabled __read_mostly = true;
static bool ksu_mount_hide_running __read_mostly = false;

/* patched .open slots inside the resolved const file_operations (rodata) */
static ksu_proc_open_fn *ksu_mounts_open_slot;
static ksu_proc_open_fn *ksu_mountinfo_open_slot;
static ksu_proc_open_fn *ksu_mountstats_open_slot;

/* saved originals (called through raw pointers -> callers are __nocfi) */
static ksu_proc_open_fn ksu_orig_mounts_open;
static ksu_proc_open_fn ksu_orig_mountinfo_open;
static ksu_proc_open_fn ksu_orig_mountstats_open;
static ksu_show_fn ksu_orig_show_vfsmnt;
static ksu_show_fn ksu_orig_show_mountinfo;
static ksu_show_fn ksu_orig_show_vfsstat;

/* substrings that only show up in a rendered mount record because of a root
 * solution; matched case-insensitively like the probes do. "/adb/" is the
 * fs-relative form used by the mount-root field and overlay lowerdir, the
 * "/data/adb" variant also covers a bare mountpoint without a trailing slash. */
static const char *const ksu_mount_markers[] = {
    "/adb/", "/data/adb", "kernelsu", "magisk", "zygisk", "/debug_ramdisk",
};

/* ancestors that must never drive an umount-list match: a coarse entry such as
 * /system or /data would swallow genuine stock submounts, and removing a stock
 * mount is as detectable as leaving a module one (it can collapse two
 * propagation-class views into one). */
static const char *const ksu_stock_ancestors[] = {
    "/",    "/system", "/system_ext", "/vendor", "/product",  "/odm",   "/data",        "/mnt",         "/storage",
    "/dev", "/proc",   "/sys",        "/apex",   "/metadata", "/cache", "/system_dlkm", "/vendor_dlkm", "/odm_dlkm",
};

/* case-insensitive substring search over a non-NUL-terminated region */
static bool ksu_region_contains(const char *hay, size_t hlen, const char *needle, size_t nlen)
{
    size_t i, j;

    if (!hay || !nlen || nlen > hlen)
        return false;
    for (i = 0; i + nlen <= hlen; i++) {
        for (j = 0; j < nlen; j++) {
            char a = hay[i + j];
            char b = needle[j];

            if (a >= 'A' && a <= 'Z')
                a += 'a' - 'A';
            if (b >= 'A' && b <= 'Z')
                b += 'a' - 'A';
            if (a != b)
                break;
        }
        if (j == nlen)
            return true;
    }
    return false;
}

static bool ksu_region_has_marker(const char *buf, size_t len)
{
    size_t i;

    for (i = 0; i < ARRAY_SIZE(ksu_mount_markers); i++) {
        if (ksu_region_contains(buf, len, ksu_mount_markers[i], strlen(ksu_mount_markers[i])))
            return true;
    }
    return false;
}

static bool ksu_path_is_stock_ancestor(const char *s)
{
    size_t i;

    for (i = 0; i < ARRAY_SIZE(ksu_stock_ancestors); i++) {
        if (!strcmp(s, ksu_stock_ancestors[i]))
            return true;
    }
    return false;
}

/* number of non-empty '/'-separated components ("/system/app/foo" -> 3) */
static int ksu_path_depth(const char *s)
{
    int d = 0;

    if (!s)
        return 0;
    while (*s) {
        while (*s == '/')
            s++;
        if (!*s)
            break;
        d++;
        while (*s && *s != '/')
            s++;
    }
    return d;
}

/*
 * Backstop match against the registered umount list. The mountpoint appears in
 * all three formats, so a hit hides the record consistently in mounts, mountinfo
 * and mountstats alike.
 *
 * Lock order: this runs inside the seq ->show callback, which the mounts
 * iterator invokes with namespace_sem held for read. The umount path takes
 * mount_list_lock(R) -> namespace_sem(W), so taking mount_list_lock(R) here
 * could deadlock against a queued writer; use trylock and skip the backstop on
 * contention (the marker scan still applies, so the hide never depends on
 * winning that race).
 */
static bool ksu_region_has_mount_list(const char *buf, size_t len)
{
    struct mount_entry *entry;
    bool hidden = false;

    if (!down_read_trylock(&mount_list_lock))
        return false;

    list_for_each_entry (entry, &mount_list, list) {
        const char *e = entry->umountable;
        size_t elen;

        if (!e)
            continue;
        if (ksu_path_is_stock_ancestor(e))
            continue;
        if (ksu_path_depth(e) < 2)
            continue;
        elen = strlen(e);
        if (elen && ksu_region_contains(buf, len, e, elen)) {
            hidden = true;
            break;
        }
    }
    up_read(&mount_list_lock);
    return hidden;
}

/*
 * Format-independent module check: inspect the mount's real root dentry path
 * instead of the rendered text. A module is a bind mount whose source subtree
 * lives under /data/adb (printed as /adb/... relative to the data superblock).
 * Only mountinfo prints that root field; mounts and mountstats do not, so this
 * catches such records everywhere and needs no populated umount list.
 *
 * A whole-filesystem mount has mnt_root == the fs root (IS_ROOT) and can never
 * be a module bind, so the path computation is skipped for it - the common case.
 */
static bool ksu_mnt_root_hidden(struct vfsmount *mnt)
{
    char *buf, *p;
    bool hit = false;

    if (!mnt || !mnt->mnt_root || IS_ROOT(mnt->mnt_root))
        return false;

    buf = (char *)__get_free_page(GFP_KERNEL);
    if (!buf)
        return false;

    p = dentry_path_raw(mnt->mnt_root, buf, PAGE_SIZE);
    if (!IS_ERR(p))
        hit = ksu_region_has_marker(p, strlen(p));

    free_page((unsigned long)buf);
    return hit;
}

/*
 * Whether the CURRENT task's mount views are filtered. Evaluated once at
 * open() time, so the reader identity is fixed for the life of the file.
 *
 *   (is_appuid || is_isolated) && (is_isolated || ksu_uid_should_umount)
 *
 * ksu_uid_should_umount already excludes the manager, su-granted apps and the
 * webview zygote, so those keep the real view. Isolated processes are always
 * filtered - they never legitimately need the module view, and this is what
 * defeats the zygote_next global-namespace probe. is_zygote() is deliberately
 * not required (unlike the umount path): that probe is not necessarily
 * zygote-descended in the same sense.
 */
static bool ksu_should_hide_mount_for_current(void)
{
    uid_t uid;
    bool isolated;

    if (!ksu_mount_hide_enabled)
        return false;

    uid = current_uid().val;
    isolated = is_isolated_process(uid);
    if (!is_appuid(uid) && !isolated)
        return false;
    if (!isolated && !ksu_uid_should_umount(uid))
        return false;

    return true;
}

/*
 * Resolve a show function the way the kernel stores it in proc_mounts::show.
 * On pre-6.1 CFI kernels that slot holds the .cfi_jt thunk, not the body, so a
 * plain symbol lookup would never match what the open path installed.
 */
static ksu_show_fn ksu_resolve_show(const char *name)
{
    void *fn = ksu_resolve_symbol_for_functable_hook(name);

    return (ksu_show_fn)(fn ? fn : (void *)find_kernel_symbol_exact(name));
}

/*
 * Core filter. The original show renders the record into the seq buffer, then we
 * scan exactly those bytes and inspect the mount's real root; on a hit from
 * either we rewind m->count so the record leaves zero output (the seq iterator
 * simply skips a zero-length element).
 *
 * On overflow the record did not fully fit: the seq layer restores the
 * pre-record offset, grows the buffer and re-invokes ->show, so pass the
 * truncated record through and scan on the retry. On a nonzero return
 * (SEQ_SKIP / error) the seq layer drops the bytes itself, so pass the code
 * through unchanged.
 *
 * Reached through the seq iterator's function pointer and calling the original
 * through a raw pointer -> __nocfi.
 *
 * Re-checking ksu_mount_hide_enabled here, rather than only at open time, makes
 * a disable take effect on file descriptors that are already open. The reverse
 * window is not closable: a descriptor opened while disabled keeps the kernel's
 * own show and never filters, so a reader that wants a clean differential can
 * hold one across a toggle. Nothing short of rejecting reads on installed
 * filters would close it, which costs more than the probe is worth.
 */
static int __nocfi ksu_filter_show(struct seq_file *m, struct vfsmount *mnt, ksu_show_fn orig)
{
    size_t start;
    int ret;

    if (!m || !ksu_mount_hide_enabled)
        return orig(m, mnt);

    start = m->count;
    ret = orig(m, mnt);
    if (ret)
        return ret; /* SEQ_SKIP / error: seq layer handles the bytes */
    if (seq_has_overflowed(m))
        return 0; /* record truncated; seq will realloc and retry */
    if (m->count <= start)
        return 0; /* nothing emitted */

    if (ksu_region_has_marker(m->buf + start, m->count - start) ||
        ksu_region_has_mount_list(m->buf + start, m->count - start) || ksu_mnt_root_hidden(mnt))
        m->count = start; /* erase the record */

    return 0;
}

static int __nocfi ksu_show_vfsmnt(struct seq_file *m, struct vfsmount *mnt)
{
    return ksu_filter_show(m, mnt, ksu_orig_show_vfsmnt);
}

static int __nocfi ksu_show_mountinfo(struct seq_file *m, struct vfsmount *mnt)
{
    return ksu_filter_show(m, mnt, ksu_orig_show_mountinfo);
}

static int __nocfi ksu_show_vfsstat(struct seq_file *m, struct vfsmount *mnt)
{
    return ksu_filter_show(m, mnt, ksu_orig_show_vfsstat);
}

/*
 * .open shims. Each runs the saved original open (which populates the seq_file
 * and its proc_mounts, including the kernel's own show pointer), then swaps
 * proc_mounts::show for the matching filter when the reader is a hide target.
 * That swap is a plain store into the per-file kmalloc'd proc_mounts, not a
 * text patch.
 */
static int __nocfi ksu_install_filter(struct file *file, ksu_show_fn expect, ksu_show_fn filter)
{
    struct seq_file *m = file->private_data;
    struct ksu_proc_mounts *p;

    if (!m || !m->private)
        return 0;
    p = (struct ksu_proc_mounts *)m->private;
    /* The kernel wrote its own show into this slot at open time. A mismatch
     * means struct proc_mounts moved: skip the swap instead of overwriting
     * whatever now sits at ->show (root.dentry on a shifted layout). */
    if (p->show != expect) {
        pr_warn_once("mount_hide: proc_mounts layout mismatch, record kept\n");
        return 0;
    }
    p->show = filter;
    return 0;
}

static int __nocfi ksu_mounts_open(struct inode *inode, struct file *file)
{
    int ret = ksu_orig_mounts_open(inode, file);
    if (!ret && ksu_should_hide_mount_for_current())
        ksu_install_filter(file, ksu_orig_show_vfsmnt, ksu_show_vfsmnt);
    return ret;
}

static int __nocfi ksu_mountinfo_open(struct inode *inode, struct file *file)
{
    int ret = ksu_orig_mountinfo_open(inode, file);
    if (!ret && ksu_should_hide_mount_for_current())
        ksu_install_filter(file, ksu_orig_show_mountinfo, ksu_show_mountinfo);
    return ret;
}

static int __nocfi ksu_mountstats_open(struct inode *inode, struct file *file)
{
    int ret = ksu_orig_mountstats_open(inode, file);
    if (!ret && ksu_should_hide_mount_for_current())
        ksu_install_filter(file, ksu_orig_show_vfsstat, ksu_show_vfsstat);
    return ret;
}

/* patch one file_operations::open; record slot + original for teardown */
static int ksu_patch_open(struct file_operations *ops, ksu_proc_open_fn newfn, ksu_proc_open_fn **slot_out,
                          ksu_proc_open_fn *orig_out, const char *name)
{
    ksu_proc_open_fn *slot = &ops->open;
    ksu_proc_open_fn nf = newfn;
    int ret;

    *orig_out = *slot;
    pr_info("mount_hide: %s.open -> %ps\n", name, (void *)*slot);
    ret = ksu_patch_text(slot, &nf, sizeof(nf), KSU_PATCH_TEXT_FLUSH_DCACHE);
    if (ret) {
        pr_err("mount_hide: patch_text %s.open err: %d\n", name, ret);
        *orig_out = NULL;
        return ret;
    }
    *slot_out = slot;
    return 0;
}

static void ksu_unhook_one(ksu_proc_open_fn **slot, ksu_proc_open_fn *orig, const char *name)
{
    int ret;

    if (!*slot || !*orig)
        return;
    ret = ksu_patch_text(*slot, orig, sizeof(*orig), KSU_PATCH_TEXT_FLUSH_DCACHE);
    if (ret)
        pr_err("mount_hide: exit: patch_text %s err: %d\n", name, ret);
    *slot = NULL;
    /* *orig stays valid on purpose: a shim already past the restore, or a
     * seq_file opened while hooked, may still call it. The synchronize_rcu() in
     * ksu_mount_hide_unhook() only covers shims that are inside .open right
     * now; it cannot reclaim an fd that already received a filter, so an rmmod
     * with such fds open still leaves them pointing into this module. */
}

static void ksu_mount_hide_unhook(void)
{
    ksu_unhook_one(&ksu_mounts_open_slot, &ksu_orig_mounts_open, "proc_mounts_operations");
    ksu_unhook_one(&ksu_mountinfo_open_slot, &ksu_orig_mountinfo_open, "proc_mountinfo_operations");
    ksu_unhook_one(&ksu_mountstats_open_slot, &ksu_orig_mountstats_open, "proc_mountstats_operations");
    /* drain shims that already entered .open before the restore above */
    synchronize_rcu();
}

/*
 * Resolve every symbol and hook all three files, or hook none: a partial hook
 * would make mounts, mountinfo and mountstats disagree for a hide target, which
 * is a cross-file differential no stock system exhibits.
 *
 * The show functions and the proc_*_operations structs are not exported and need
 * CONFIG_KALLSYMS_ALL (enabled by GKI). If a target ever fails to resolve them,
 * the intended fallback is an LSM file_open hook plus the infra/file_wrapper.c
 * read-wrapper pattern (materialize the output, drop hidden lines, serve from a
 * per-file side buffer freed in .release).
 */
static int ksu_mount_hide_enable(void)
{
    struct file_operations *ops_mounts, *ops_mountinfo, *ops_mountstats;
    int ret;

    pr_info("mount_hide: init mount hide\n");

    ksu_orig_show_vfsmnt = ksu_resolve_show("show_vfsmnt");
    ksu_orig_show_mountinfo = ksu_resolve_show("show_mountinfo");
    /* NOTE: the mountstats show symbol is show_vfsstat, NOT show_mountstats */
    ksu_orig_show_vfsstat = ksu_resolve_show("show_vfsstat");
    if (!ksu_orig_show_vfsmnt || !ksu_orig_show_mountinfo || !ksu_orig_show_vfsstat) {
        pr_err("mount_hide: show fns unresolved (vfsmnt=%d mountinfo=%d vfsstat=%d), refusing partial hook\n",
               !!ksu_orig_show_vfsmnt, !!ksu_orig_show_mountinfo, !!ksu_orig_show_vfsstat);
        return -ENOSYS;
    }

    ops_mounts = (struct file_operations *)find_kernel_symbol_exact("proc_mounts_operations");
    ops_mountinfo = (struct file_operations *)find_kernel_symbol_exact("proc_mountinfo_operations");
    ops_mountstats = (struct file_operations *)find_kernel_symbol_exact("proc_mountstats_operations");
    if (!ops_mounts || !ops_mountinfo || !ops_mountstats) {
        pr_err("mount_hide: ops unresolved (mounts=%d mountinfo=%d mountstats=%d), refusing partial hook\n",
               !!ops_mounts, !!ops_mountinfo, !!ops_mountstats);
        return -ENOSYS;
    }

    ret = ksu_patch_open(ops_mounts, ksu_mounts_open, &ksu_mounts_open_slot, &ksu_orig_mounts_open,
                         "proc_mounts_operations");
    if (ret)
        goto fail;
    ret = ksu_patch_open(ops_mountinfo, ksu_mountinfo_open, &ksu_mountinfo_open_slot, &ksu_orig_mountinfo_open,
                         "proc_mountinfo_operations");
    if (ret)
        goto fail;
    ret = ksu_patch_open(ops_mountstats, ksu_mountstats_open, &ksu_mountstats_open_slot, &ksu_orig_mountstats_open,
                         "proc_mountstats_operations");
    if (ret)
        goto fail;

    pr_info("mount_hide: enabled (3/3 files hooked)\n");
    return 0;

fail:
    /* roll back any slot already patched so the three files stay consistent */
    ksu_mount_hide_unhook();
    return ret;
}

static void ksu_mount_hide_disable(void)
{
    pr_info("mount_hide: exit mount hide\n");
    ksu_mount_hide_unhook();
}

static int mount_hide_feature_get(u64 *value)
{
    /* Report what the kernel actually does. enabled without a live hook
     * filters nothing, and a 1 here would be a state the manager renders as
     * protected while the records are still there. */
    *value = (ksu_mount_hide_enabled && ksu_mount_hide_running) ? 1 : 0;
    return 0;
}

static int mount_hide_feature_set(u64 value)
{
    bool enable = value != 0;
    int ret = 0;

    pr_info("mount_hide: set to %d\n", enable);
    mutex_lock(&ksu_mount_hide_mutex);
    if (enable && !ksu_mount_hide_running) {
        ret = ksu_mount_hide_enable();
        if (ret)
            goto out; /* keep the previous state rather than claim a hook */
        ksu_mount_hide_running = true;
    }
    ksu_mount_hide_enabled = enable;
out:
    /* Disabling keeps the .open hooks installed: the filter is gated on
     * ksu_mount_hide_enabled, so every open becomes a pure pass-through and no
     * repeated rodata patching is needed. The hooks are torn down at exit. */
    mutex_unlock(&ksu_mount_hide_mutex);
    return ret;
}

static const struct ksu_feature_handler mount_hide_handler = {
    .feature_id = KSU_FEATURE_MOUNT_HIDE,
    .name = "mount_hide",
    .get_handler = mount_hide_feature_get,
    .set_handler = mount_hide_feature_set,
};

void __init ksu_mount_hide_init(void)
{
    if (ksu_register_feature_handler(&mount_hide_handler))
        pr_err("Failed to register mount_hide feature handler\n");

    /* default enabled: install the hooks up front */
    mutex_lock(&ksu_mount_hide_mutex);
    if (ksu_mount_hide_enabled && !ksu_mount_hide_running) {
        if (!ksu_mount_hide_enable())
            ksu_mount_hide_running = true;
    }
    mutex_unlock(&ksu_mount_hide_mutex);
}

void __exit ksu_mount_hide_exit(void)
{
    mutex_lock(&ksu_mount_hide_mutex);
    /* Stop installing filters before the slots go back: an open that raced
     * past the restore would otherwise keep a pointer into this module. */
    ksu_mount_hide_enabled = false;
    if (ksu_mount_hide_running) {
        ksu_mount_hide_disable();
        ksu_mount_hide_running = false;
    }
    mutex_unlock(&ksu_mount_hide_mutex);
    ksu_unregister_feature_handler(KSU_FEATURE_MOUNT_HIDE);
}
