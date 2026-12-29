//! Desktop texture extraction. Both instruction paths feed the same statistics.
use crate::science::{channel_statistics, ChannelHistogram};
use anyhow::{ensure, Result};

pub(crate) fn channel(src: &[u8], h: usize, w: usize) -> Result<[f64; 30]> {
    ensure!(
        !src.is_empty() && h.checked_mul(w) == Some(src.len()),
        "Invalid channel dimensions"
    );
    Ok(channel_statistics::<true>(src, h, w, histogram(src, h, w)))
}

fn histogram(src: &[u8], h: usize, w: usize) -> ChannelHistogram {
    #[cfg(target_arch = "x86_64")]
    if w >= 6 && h >= 3 && is_x86_feature_detected!("avx2") {
        let mut counts = ChannelHistogram::new();
        // SAFETY: runtime dispatch verifies AVX2 support, including OS support.
        unsafe { visit_avx2(src, h, w, |i, code| counts.record(src[i], code)) };
        return counts;
    }
    ChannelHistogram::scalar(src, h, w)
}

// Preserve the scalar neighbor order and separate f64 multiply/add operations.
// The outer border and any incomplete group use the original zero-padding rule.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn visit_avx2(src: &[u8], h: usize, w: usize, mut emit: impl FnMut(usize, u8)) {
    use crate::science::{lbp, DIAGONAL};
    use std::arch::x86_64::*;
    let one = _mm256_set1_pd(1.);
    let offset = _mm256_set1_pd(DIAGONAL);
    let blend =
        |a, b, t| _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(one, t), a), _mm256_mul_pd(t, b));
    for r in 0..h {
        let row = r * w;
        let mut c = 0;
        if r != 0 && r + 1 < h && w >= 6 {
            emit(row, lbp(src, h, w, r, 0));
            c = 1;
            // Recompute fractions from each coordinate. A constant fraction would
            // round differently near powers of two and change threshold ties.
            let up = _mm256_set1_pd((r as f64 - DIAGONAL) - (r - 1) as f64);
            let down = _mm256_set1_pd((r as f64 + DIAGONAL) - r as f64);
            // Four centers and their east neighbors must fit on this row.
            while c + 4 < w {
                let idx = row + c;
                let pixels = |p| {
                    let bytes = i32::from_le_bytes(src[p..p + 4].try_into().unwrap());
                    _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(bytes)))
                };
                let xy = _mm256_add_pd(_mm256_set1_pd(c as f64), _mm256_setr_pd(0., 1., 2., 3.));
                let left = _mm256_sub_pd(_mm256_sub_pd(xy, offset), _mm256_sub_pd(xy, one));
                let right = _mm256_sub_pd(_mm256_add_pd(xy, offset), xy);
                let mid = pixels(idx);
                let north = pixels(idx - w);
                let south = pixels(idx + w);
                let west = pixels(idx - 1);
                let east = pixels(idx + 1);
                let l = blend(west, mid, left);
                let rt = blend(mid, east, right);
                let ne = blend(blend(north, pixels(idx - w + 1), right), rt, up);
                let nw = blend(blend(pixels(idx - w - 1), north, left), l, up);
                let sw = blend(l, blend(pixels(idx + w - 1), south, left), down);
                let se = blend(rt, blend(south, pixels(idx + w + 1), right), down);
                let mut codes = _mm256_setzero_si256();
                for (bit, v) in [east, ne, north, nw, west, sw, south, se]
                    .into_iter()
                    .enumerate()
                {
                    let cmp = _mm256_castpd_si256(_mm256_cmp_pd::<_CMP_GE_OQ>(v, mid));
                    codes =
                        _mm256_or_si256(codes, _mm256_and_si256(cmp, _mm256_set1_epi64x(1 << bit)));
                }
                // SAFETY: the vector contains exactly four initialized 64-bit lanes.
                let lanes: [u64; 4] = unsafe { std::mem::transmute(codes) };
                for (i, code) in lanes.into_iter().enumerate() {
                    emit(idx + i, code as u8);
                }
                c += 4;
            }
        }
        for x in c..w {
            emit(row + x, lbp(src, h, w, r, x));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::science;

    #[test]
    fn rejects_mismatched_channels() {
        assert!(channel(&[], 0, 1).is_err());
        assert!(channel(&[0; 6], 2, 4).is_err());
        assert!(channel(&[0], usize::MAX, 2).is_err());
    }

    #[test]
    fn channel_matches_dense_scalar_for_borders_ties_and_tails() {
        let mut seed = 1234567u32;
        for (h, w) in [
            (1, 1),
            (9, 3),
            (1, 20),
            (3, 6),
            (7, 7),
            (9, 8),
            (13, 9),
            (57, 63),
            (128, 513),
            (515, 256),
            (7, 2051),
        ] {
            for kind in 0..5 {
                let data: Vec<u8> = (0..h * w)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        match kind {
                            0 => 0,
                            1 => 255,
                            2 => (i / w) as u8,
                            3 => (seed >> 30) as u8,
                            _ => (seed >> 24) as u8,
                        }
                    })
                    .collect();
                let scalar = ChannelHistogram::scalar(&data, h, w);
                let expected = channel_statistics::<false>(&data, h, w, scalar);
                let fallback =
                    channel_statistics::<true>(&data, h, w, ChannelHistogram::scalar(&data, h, w));
                let actual = channel(&data, h, w).unwrap();
                for values in [fallback, actual] {
                    for (i, (v, reference)) in values.iter().zip(expected).enumerate() {
                        assert!(
                            (v.is_nan() && reference.is_nan())
                                || v.to_bits() == reference.to_bits(),
                            "feature {i}, {w} × {h}, pattern {kind}: {v} vs {reference}"
                        );
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    let mut n = 0;
                    // SAFETY: same CPU guard as the production dispatcher.
                    unsafe {
                        visit_avx2(&data, h, w, |idx, v| {
                            assert_eq!(idx, n);
                            assert_eq!(v, science::lbp(&data, h, w, idx / w, idx % w));
                            n += 1;
                        });
                    }
                    assert_eq!(n, h * w);
                }
            }
        }
    }
}
