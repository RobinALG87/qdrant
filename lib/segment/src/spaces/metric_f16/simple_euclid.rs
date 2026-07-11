use common::types::ScoreType;
use half::f16;
use num_traits::Float;

use crate::data_types::vectors::{DenseVector, TypedDenseVector, VectorElementTypeHalf};
use crate::spaces::metric::Metric;
#[cfg(target_arch = "x86_64")]
use crate::spaces::metric_f16::avx::euclid::avx_euclid_similarity_half;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(windows)))]
use crate::spaces::metric_f16::neon::euclid::neon_euclid_similarity_half;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::spaces::metric_f16::sse::euclid::sse_euclid_similarity_half;
#[cfg(target_arch = "x86_64")]
use crate::spaces::simple::MIN_DIM_SIZE_AVX;
use crate::spaces::simple::{EuclidMetric, MIN_DIM_SIZE_SIMD};
use crate::types::Distance;

impl Metric<VectorElementTypeHalf> for EuclidMetric {
    fn distance() -> Distance {
        Distance::Euclid
    }

    fn similarity(v1: &[VectorElementTypeHalf], v2: &[VectorElementTypeHalf]) -> ScoreType {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
                && v1.len() >= MIN_DIM_SIZE_AVX
            {
                return unsafe { avx_euclid_similarity_half(v1, v2) };
            }
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("sse") && v1.len() >= MIN_DIM_SIZE_SIMD {
                return unsafe { sse_euclid_similarity_half(v1, v2) };
            }
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(windows)))]
        {
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("fp16")
                && v1.len() >= MIN_DIM_SIZE_SIMD
            {
                return unsafe { neon_euclid_similarity_half(v1, v2) };
            }
        }

        euclid_similarity_half(v1, v2)
    }

    fn query_similarity(
        query: &TypedDenseVector<VectorElementTypeHalf>,
        vector: &[VectorElementTypeHalf],
    ) -> ScoreType {
        Self::similarity(query, vector)
    }

    fn preprocess(vector: DenseVector) -> DenseVector {
        vector
    }
}

pub fn euclid_similarity_half(
    v1: &[VectorElementTypeHalf],
    v2: &[VectorElementTypeHalf],
) -> ScoreType {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| (f16::to_f32(*a) - f16::to_f32(*b)).powi(2))
        .sum::<f32>()
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::EuclidMetric;
    use crate::spaces::metric::Metric;

    #[test]
    fn zero_padding_preserves_float16_euclid_ordering() {
        let point_25 = [
            -6.579045, 5.6852145, -6.686334, 6.708689, -8.171157, -5.6230984,
            5.9463387, -5.827834, 7.5918565, -0.7204742, 9.05477, -2.3845215,
            6.7320204, 0.72768617, -3.8777387,
        ];
        let point_52 = [
            -4.7517405, 1.8152794, 9.647952, -9.226715, -6.0491815, 6.0290413,
            7.616709, -9.554953, 9.285732, -6.9454865, -2.5286918, 8.803377,
            2.0392387, -1.2635092, 1.1623149,
        ];
        let query = [
            -4.209245, -2.181154, 8.04103, -6.90443, -5.979087, -7.764691,
            2.4396703, -2.6092854, 7.315669, -1.8947657, 8.510455, 1.6322479,
            4.300124, 3.5223904, -2.6421325,
        ];

        let point_25: Vec<_> = point_25.into_iter().map(f16::from_f32).collect();
        let point_52: Vec<_> = point_52.into_iter().map(f16::from_f32).collect();
        let query: Vec<_> = query.into_iter().map(f16::from_f32).collect();

        let original_25 = EuclidMetric::similarity(&query, &point_25);
        let original_52 = EuclidMetric::similarity(&query, &point_52);

        let zeroes = [f16::from_f32(0.0); 3];
        let padded_query = query.iter().copied().chain(zeroes).collect::<Vec<_>>();
        let padded_25 = point_25.iter().copied().chain(zeroes).collect::<Vec<_>>();
        let padded_52 = point_52.iter().copied().chain(zeroes).collect::<Vec<_>>();

        let padded_25 = EuclidMetric::similarity(&padded_query, &padded_25);
        let padded_52 = EuclidMetric::similarity(&padded_query, &padded_52);

        assert!((original_25 - padded_25).abs() < 1e-3);
        assert!((original_52 - padded_52).abs() < 1e-3);
        assert!(original_52 > original_25);
        assert!(padded_52 > padded_25);
    }

    #[test]
    fn mixed_trailing_dimensions_use_consistent_float32_arithmetic() {
        let point = [
            -4.7517405, 1.8152794, 9.647952, -9.226715, -6.0491815, 6.0290413,
            7.616709, -9.554953, 9.285732, -6.9454865, -2.5286918, 8.803377,
            2.0392387, -1.2635092, 1.1623149,
        ];
        let query = [
            -4.209245, -2.181154, 8.04103, -6.90443, -5.979087, -7.764691,
            2.4396703, -2.6092854, 7.315669, -1.8947657, 8.510455, 1.6322479,
            4.300124, 3.5223904, -2.6421325,
        ];

        let point: Vec<_> = point.into_iter().map(f16::from_f32).collect();
        let query: Vec<_> = query.into_iter().map(f16::from_f32).collect();
        let zeroes = [f16::from_f32(0.0); 2];
        let query = query.iter().copied().chain(zeroes).collect::<Vec<_>>();
        let candidate_with_zero_tail = point
            .iter()
            .copied()
            .chain([f16::from_f32(0.0); 2])
            .collect::<Vec<_>>();
        let candidate_with_nonzero_tail = point
            .iter()
            .copied()
            .chain([f16::from_f32(0.01), f16::from_f32(0.0)])
            .collect::<Vec<_>>();

        let zero_tail_score = EuclidMetric::similarity(&query, &candidate_with_zero_tail);
        let nonzero_tail_score = EuclidMetric::similarity(&query, &candidate_with_nonzero_tail);

        assert!(zero_tail_score > nonzero_tail_score);
    }
}

