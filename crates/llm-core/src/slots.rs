//! Object-slot masks and masked latent loss for C-JEPA-style world models.

/// Mask flags over `(history + horizon) * slots` tokens. A selected slot is masked at
/// every history step after `t=0` (the identity anchor stays visible); every future
/// token is masked.
pub fn object_mask(
    history: usize,
    horizon: usize,
    slots: usize,
    selected: &[usize],
) -> Result<Vec<bool>, String> {
    if history == 0 || horizon == 0 || slots == 0 {
        return Err("history, horizon and slots must be non-zero".into());
    }
    if selected.is_empty() {
        return Err("select at least one slot".into());
    }
    let mut seen = vec![false; slots];
    for &i in selected {
        if i >= slots {
            return Err(format!("slot {i} out of range for {slots} slots"));
        }
        if seen[i] {
            return Err(format!("slot {i} selected twice"));
        }
        seen[i] = true;
    }
    let steps = history
        .checked_add(horizon)
        .ok_or_else(|| "step count overflow".to_string())?;
    let total = steps
        .checked_mul(slots)
        .ok_or_else(|| "mask size overflow".to_string())?;
    let mut mask = vec![false; total];
    for t in 0..steps {
        if t >= history {
            // `(t + 1) * slots <= total` because `t < steps` and `total` passed checked_mul.
            mask[t * slots..(t + 1) * slots].fill(true);
        } else if t > 0 {
            for (slot, on) in seen.iter().enumerate() {
                if *on {
                    mask[t * slots + slot] = true;
                }
            }
        }
    }
    Ok(mask)
}

/// Mean squared error over the entries selected by `mask`, ignoring values in
/// unselected entries. `mask` has one flag per entry; `slot_dim` values per entry.
/// `object_mask` returns one flag per token, so pass `slot_dim` = latent width to
/// compose it directly.
pub fn masked_slot_mse(
    pred: &[f32],
    target: &[f32],
    mask: &[bool],
    slot_dim: usize,
) -> Result<f32, String> {
    if slot_dim == 0 || mask.is_empty() {
        return Err("empty slot mask or slot width".into());
    }
    let want = mask
        .len()
        .checked_mul(slot_dim)
        .ok_or_else(|| "slot shape overflow".to_string())?;
    if pred.len() != want || target.len() != want {
        return Err(format!(
            "length mismatch: pred {}, target {}, expected {}",
            pred.len(),
            target.len(),
            want
        ));
    }
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for (slot, selected) in mask.iter().enumerate() {
        if !*selected {
            continue;
        }
        let start = slot * slot_dim;
        for i in start..start + slot_dim {
            let e = pred[i] - target[i];
            if !e.is_finite() {
                return Err("non-finite value in masked slot".into());
            }
            sum += e * e;
            if !sum.is_finite() {
                return Err("masked slot loss overflow".into());
            }
            n += 1;
        }
    }
    if n == 0 {
        return Err("mask selects no slot".into());
    }
    Ok(sum / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_mask_covers_future_and_masked_history_except_anchor() {
        let m = object_mask(3, 2, 4, &[1]).unwrap();
        assert_eq!(m.len(), 20);
        // history: t0 anchor is visible, t1/t2 masked for slot 1 only
        for t in 0..3 {
            for s in 0..4 {
                let want = t > 0 && s == 1;
                assert_eq!(m[t * 4 + s], want, "t={t} s={s}");
            }
        }
        // future: every slot masked
        assert!(m[12..].iter().all(|x| *x));
    }

    #[test]
    fn object_mask_rejects_bad_selection() {
        assert!(object_mask(0, 2, 4, &[1]).is_err());
        assert!(object_mask(3, 0, 4, &[1]).is_err());
        assert!(object_mask(3, 2, 4, &[4]).is_err());
        assert!(object_mask(3, 2, 4, &[1, 1]).is_err());
        assert!(object_mask(3, 2, 4, &[]).is_err());
    }

    #[test]
    fn masked_slot_mse_averages_only_masked_slot_values() {
        let got = masked_slot_mse(
            &[0.0, 0.0, 9.0, 9.0],
            &[1.0, 1.0, 3.0, 3.0],
            &[true, false],
            2,
        )
        .unwrap();
        assert!((got - 1.0).abs() < 1e-6, "got {got}");
    }

    #[test]
    fn object_mask_composes_with_token_mse() {
        let mask = object_mask(3, 2, 4, &[1]).unwrap();
        let pred = vec![1.0f32; mask.len()];
        let target = vec![0.0f32; mask.len()];
        let got = masked_slot_mse(&pred, &target, &mask, 1).unwrap();
        assert!((got - 1.0).abs() < 1e-6, "got {got}");
        assert!(
            masked_slot_mse(&pred[..mask.len() - 1], &target[..mask.len() - 1], &mask, 1).is_err()
        );
        assert!(masked_slot_mse(&pred, &target, &[false; 20], 1).is_err());
    }

    #[test]
    fn masked_slot_mse_rejects_empty_mask_and_bad_shape() {
        assert!(masked_slot_mse(&[0.0, 0.0], &[1.0, 1.0], &[false], 2).is_err());
        assert!(masked_slot_mse(&[0.0], &[1.0, 1.0], &[true], 2).is_err());
        assert!(masked_slot_mse(&[f32::NAN, 0.0], &[0.0, 0.0], &[true], 2).is_err());
        assert!(masked_slot_mse(&[0.0], &[0.0], &[true], 0).is_err());
        assert!(
            masked_slot_mse(&[f32::MAX, -f32::MAX], &[-f32::MAX, f32::MAX], &[true], 2).is_err()
        );
    }
}
