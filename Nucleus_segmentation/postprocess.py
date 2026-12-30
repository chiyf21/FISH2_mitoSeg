"""FISH2 V5 single-cell mask cleanup on the original ZYX grid."""

import numpy as np
from scipy import ndimage as ndi


def compute_em_bad_z(vol: np.ndarray, cell_repaired: np.ndarray, pad: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Z, H, W = vol.shape
    if cell_repaired.any():
        _, ys, xs = np.where(cell_repaired)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(H, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(W, int(xs.max()) + 1 + pad)
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    sub = vol[:, y0:y1, x0:x1]
    frac_black = (sub <= 1).mean(axis=(1, 2))
    frac_white = (sub >= 254).mean(axis=(1, 2))
    em_bad_z = (frac_black > 0.05) | (frac_white > 0.05)
    return em_bad_z, frac_black, frac_white


def _fast_fill_holes(mask: np.ndarray) -> np.ndarray:
    """Bit-identical to ndi.binary_fill_holes using O(N) single-pass ndi.label on tight bbox."""
    if not mask.any():
        return mask.copy()
    coords = np.where(mask)
    slices = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)
    sub = mask[slices]
    padded = np.pad(sub, 1, mode="constant", constant_values=False)
    lbl, _ = ndi.label(~padded)
    bg = lbl[(0,) * mask.ndim]
    inner = (slice(1, -1),) * mask.ndim
    out = mask.copy()
    out[slices] = lbl[inner] != bg
    return out


def fast_repair_cell_zero_deduction(cell_mask: np.ndarray) -> np.ndarray:
    """Repair the input cell mask with single-pass hole filling."""
    cell = cell_mask.astype(bool, copy=False)
    if not np.any(cell):
        return cell.copy()
    zs, ys, xs = np.where(cell)
    z0, z1 = int(zs.min()), int(zs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    repaired = cell.copy()
    if cell.shape[0] >= 2:
        sub = cell[:, y0:y1, x0:x1]
        padded = np.pad(sub, ((1, 1), (0, 0), (0, 0)), mode="edge")
        closed = ndi.binary_closing(padded, structure=np.ones((3, 1, 1), dtype=bool))
        repaired[:, y0:y1, x0:x1] = closed[1:-1]
    for z in range(z0, z1):
        sl = repaired[z, y0:y1, x0:x1]
        if np.any(sl):
            repaired[z, y0:y1, x0:x1] = _fast_fill_holes(sl)
    repaired = _fast_fill_holes(repaired)
    deducted = int(np.count_nonzero(cell & ~repaired))
    assert deducted == 0, f"Zero-deduction invariant violated: deducted={deducted}"
    return repaired


def fill_small_2d_holes(sl: np.ndarray, max_frac: float = 0.15) -> np.ndarray:
    area = int(sl.sum())
    if area == 0:
        return sl
    ys, xs = np.where(sl)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = sl[y0:y1, x0:x1]
    padded = np.pad(sub, 1, mode="constant", constant_values=False)
    lbl_bg, _ = ndi.label(~padded)
    filled = lbl_bg[1:-1, 1:-1] != lbl_bg[0, 0]
    holes = filled & ~sub
    if not holes.any():
        return sl
    lbl, n = ndi.label(holes, structure=np.ones((3, 3), dtype=int))
    max_area = max_frac * area
    out = sl.copy()
    out_sub = out[y0:y1, x0:x1]
    sizes = np.bincount(lbl.ravel())
    for cid in range(1, n + 1):
        if sizes[cid] <= max_area:
            out_sub[lbl == cid] = True
    return out


def sdf_2d(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, -1e6, dtype=np.float32)
    if mask.all():
        return np.full(mask.shape, 1e6, dtype=np.float32)
    d_in = ndi.distance_transform_edt(mask)
    d_out = ndi.distance_transform_edt(~mask)
    return (d_in - d_out).astype(np.float32)


def postproc_v5(
    raw_nuc: np.ndarray,
    em_bad_z: np.ndarray,
    cell_repaired: np.ndarray,
    max_hole_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reusable 3D nucleus postprocessing without hard cell clipping."""
    Z, H, W = raw_nuc.shape
    struct8 = np.ones((3, 3), dtype=int)
    struct26 = np.ones((3, 3, 3), dtype=int)

    # 1. 2D target selection without hard cell clipping (bbox-accelerated)
    sel = np.zeros((Z, H, W), dtype=bool)
    border_guard_layers = 0
    for z in range(Z):
        if em_bad_z[z]:
            continue
        rm = raw_nuc[z]
        if not rm.any():
            continue
        cm = cell_repaired[z]
        if not cm.any():
            continue
        ry, rx = np.where(rm)
        ry0, ry1 = int(ry.min()), int(ry.max()) + 1
        rx0, rx1 = int(rx.min()), int(rx.max()) + 1
        rm_sub = rm[ry0:ry1, rx0:rx1]
        cm_sub = cm[ry0:ry1, rx0:rx1]
        if not cm_sub.any():
            continue
        lbl, n = ndi.label(rm_sub, structure=struct8)
        if n == 0:
            continue
        sizes = np.bincount(lbl.ravel())
        in_cell_counts = np.bincount(lbl[cm_sub].ravel(), minlength=n + 1)
        best_cid = 0
        best_in = 0
        for cid in range(1, n + 1):
            ic = int(in_cell_counts[cid])
            if ic > best_in:
                best_in = ic
                best_cid = cid
        if best_cid == 0 or best_in == 0:
            continue
        picked_ids = []
        for cid in range(1, n + 1):
            ic = int(in_cell_counts[cid])
            if ic == 0:
                continue
            area = int(sizes[cid])
            if cid == best_cid or (ic / area >= 0.50 and ic >= 200):
                picked_ids.append(cid)
        out_sub = np.zeros(rm_sub.shape, dtype=bool)
        guarded_this_z = False
        for cid in picked_ids:
            comp = lbl == cid
            touches_border = (
                (ry0 == 0 and comp[0, :].any())
                or (ry1 == H and comp[-1, :].any())
                or (rx0 == 0 and comp[:, 0].any())
                or (rx1 == W and comp[:, -1].any())
            )
            outside_frac = float((comp & ~cm_sub).sum()) / max(1, int(comp.sum()))
            if touches_border and outside_frac > 0.25:
                comp = comp & cm_sub
                guarded_this_z = True
            out_sub |= comp
        if guarded_this_z:
            border_guard_layers += 1
        sel[z, ry0:ry1, rx0:rx1] = out_sub

    areas = sel.sum(axis=(1, 2)).astype(np.int64)
    in_cell_areas = (sel & cell_repaired).sum(axis=(1, 2)).astype(np.int64)
    if in_cell_areas.max() == 0:
        empty = np.zeros((Z, H, W), dtype=bool)
        return empty, np.zeros(Z, dtype=bool), {
            "z_lo": -1,
            "z_hi": -1,
            "z_peak": -1,
            "em_bad_layers": int(em_bad_z.sum()),
            "drop_bad_layers": 0,
            "interp_layers": 0,
            "max_interp_run": 0,
            "border_guard_layers": border_guard_layers,
            "interp_z_indices": [],
            "em_bad_z_indices": [int(i) for i in np.where(em_bad_z)[0]],
            "drop_bad_z_indices": [],
        }

    # 2. Main contiguous Z span: z_peak anchored to 7-slice sliding sum of in-cell mass
    win7 = np.array([in_cell_areas[max(0, z - 3) : min(Z, z + 4)].sum() for z in range(Z)], dtype=np.int64)
    z_c = int(np.argmax(win7))
    w_lo, w_hi = max(0, z_c - 3), min(Z, z_c + 4)
    z_peak = w_lo + int(np.argmax(in_cell_areas[w_lo:w_hi]))

    # 2b. Unified XY-overlap-gated gap bridging (Direction 1: gap <= 2)
    def walk(step: int) -> int:
        last_good = z_peak
        gap = 0
        saw_em_bad = False
        z = z_peak + step
        while 0 <= z < Z:
            if em_bad_z[z]:
                saw_em_bad = True
                z += step
                continue
            if areas[z] > 0:
                if gap == 0 and not saw_em_bad:
                    last_good = z
                else:
                    m_min = min(int(areas[last_good]), int(areas[z]))
                    ov = int((sel[last_good] & sel[z]).sum())
                    if gap == 0:
                        if m_min > 0 and ov >= 0.20 * m_min:
                            last_good = z
                            saw_em_bad = False
                        else:
                            break
                    else:
                        if m_min >= 10000 and ov >= 0.20 * m_min:
                            last_good = z
                            gap = 0
                            saw_em_bad = False
                        else:
                            gap += 1
                            if gap > 2:
                                break
            else:
                gap += 1
                if gap > 2:
                    break
            z += step
        return last_good

    z_lo = walk(-1)
    z_hi = walk(1)

    # 3. Drop-bad slice detection inside [z_lo+3, z_hi-3] vs up to 4 nearest nonzero good neighbors
    drop_bad_z = np.zeros(Z, dtype=bool)
    for z in range(z_lo + 3, z_hi - 2):
        if em_bad_z[z]:
            continue
        nbr_areas = []
        d = 1
        while len(nbr_areas) < 4 and (z - d >= z_lo or z + d <= z_hi):
            if z - d >= z_lo and not em_bad_z[z - d] and areas[z - d] > 0:
                nbr_areas.append(int(areas[z - d]))
            if len(nbr_areas) >= 4:
                break
            if z + d <= z_hi and not em_bad_z[z + d] and areas[z + d] > 0:
                nbr_areas.append(int(areas[z + d]))
            d += 1
        if nbr_areas:
            med_area = float(np.median(nbr_areas))
            if areas[z] < 0.65 * med_area:
                drop_bad_z[z] = True

    interp_z = np.zeros(Z, dtype=bool)
    interp_z[z_lo : z_hi + 1] = em_bad_z[z_lo : z_hi + 1] | drop_bad_z[z_lo : z_hi + 1]

    # 4. Cross-gap 3-slice Z majority vote across 1-2 slice bad/interp gaps
    med = sel.copy()
    good_list = [z for z in range(z_lo, z_hi + 1) if not interp_z[z] and not em_bad_z[z]]
    for idx in range(1, len(good_list) - 1):
        zp, zc, zn = good_list[idx - 1], good_list[idx], good_list[idx + 1]
        if (zc - zp) <= 3 and (zn - zc) <= 3:
            med[zc] = (sel[zp] & sel[zc]) | (sel[zc] & sel[zn]) | (sel[zp] & sel[zn])

    # 5. 2D SDF linear interpolation across every contiguous interp_z run
    out = med.copy()
    z = z_lo
    while z <= z_hi:
        if not interp_z[z]:
            z += 1
            continue
        r0 = z
        while z <= z_hi and interp_z[z]:
            z += 1
        r1 = z - 1
        a, b = r0 - 1, r1 + 1
        if a < 0 or b >= Z:
            continue
        ma_full, mb_full = med[a], med[b]
        union = ma_full | mb_full
        if not union.any():
            out[r0 : r1 + 1] = False
            continue
        ys, xs = np.where(union)
        y0 = max(0, int(ys.min()) - 8)
        y1 = min(H, int(ys.max()) + 1 + 8)
        x0 = max(0, int(xs.min()) - 8)
        x1 = min(W, int(xs.max()) + 1 + 8)
        sa = sdf_2d(ma_full[y0:y1, x0:x1])
        sb = sdf_2d(mb_full[y0:y1, x0:x1])
        denom = float(b - a)
        for zi in range(r0, r1 + 1):
            t = (zi - a) / denom
            interp_sl = ((1.0 - t) * sa + t * sb) > 0.0
            out[zi] = False
            out[zi, y0:y1, x0:x1] = interp_sl

    # 6. Keep largest 3D 26-CC overlapping cell_repaired (bbox-accelerated)
    if not out.any():
        clean = np.zeros_like(out)
    else:
        oz, oy, ox = np.where(out)
        z0, z1 = int(oz.min()), int(oz.max()) + 1
        y0, y1 = int(oy.min()), int(oy.max()) + 1
        x0, x1 = int(ox.min()), int(ox.max()) + 1
        out_sub = out[z0:z1, y0:y1, x0:x1]
        cell_sub = cell_repaired[z0:z1, y0:y1, x0:x1]
        lbl3, n3 = ndi.label(out_sub, structure=struct26)
        clean = np.zeros_like(out)
        if n3 > 0:
            ov = np.bincount(lbl3[cell_sub].ravel(), minlength=n3 + 1)
            ov[0] = 0
            if ov.max() > 0:
                best3 = int(np.argmax(ov))
                clean[z0:z1, y0:y1, x0:x1] = lbl3 == best3

    # 7. Fill small 2D holes (<=15% of slice area) & fast O(N) 3D fill holes
    for zi in range(Z):
        if clean[zi].any():
            clean[zi] = fill_small_2d_holes(clean[zi], max_frac=max_hole_frac)
    clean = _fast_fill_holes(clean)

    final_interp_z = interp_z & clean.any(axis=(1, 2))
    max_interp_run = 0
    cur_run = 0
    for flag in final_interp_z:
        if flag:
            cur_run += 1
            if cur_run > max_interp_run:
                max_interp_run = cur_run
        else:
            cur_run = 0
    stats = {
        "z_lo": int(z_lo),
        "z_hi": int(z_hi),
        "z_peak": int(z_peak),
        "em_bad_layers": int(em_bad_z[z_lo : z_hi + 1].sum()),
        "drop_bad_layers": int(drop_bad_z.sum()),
        "interp_layers": int(final_interp_z.sum()),
        "max_interp_run": int(max_interp_run),
        "border_guard_layers": int(border_guard_layers),
        "interp_z_indices": [int(i) for i in np.where(final_interp_z)[0]],
        "em_bad_z_indices": [int(i) for i in np.where(em_bad_z)[0]],
        "drop_bad_z_indices": [int(i) for i in np.where(drop_bad_z)[0]],
    }
    return clean, final_interp_z, stats
