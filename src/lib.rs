//! Experimental Vulkan backend for the Vietnamese TinyASR Zapformer.
mod encoder;
mod gpu;

pub use tinyasr::zapformer::ZapEncoder;

/// Encoder allocation accounting, not process working-set or GPU telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStats {
    pub scratch_high_water_bytes: usize,
    pub resident_parameter_bytes: usize,
    pub packed_int4_matrices: usize,
    pub grouped_int8_matrices: usize,
    /// Cumulative host-side first-use conversion and upload time.
    pub weight_preparation_ns: u128,
}

/// Keeps the same model and language embedding alive for the GPU weight cache.
pub struct IrisEncoder<'a> {
    graph: encoder::Graph,
    model: &'a ZapEncoder,
    language: &'a [f32],
}

impl<'a> IrisEncoder<'a> {
    /// Requires the pinned Vietnamese model and a compatible Iris Xe device.
    /// This experimental backend panics on incompatible devices or dimensions.
    pub fn new(model: &'a ZapEncoder, language: &'a [f32]) -> Self {
        assert_eq!(language.len(), 256);
        assert!(language.iter().all(|v| v.is_finite()), "non-finite language embedding");
        Self {
            graph: encoder::Graph::new(),
            model,
            language,
        }
    }

    /// Encode a complete segment of 9 to 2,607 frames, 80 floats per frame.
    /// Returns flattened 512-channel output and the output frame count.
    pub fn encode(&mut self, features: &[f32]) -> (Vec<f32>, usize) {
        assert_eq!(features.len() % 80, 0);
        assert!((9..=2607).contains(&(features.len() / 80)), "unsupported frame count");
        assert!(features.iter().all(|v| v.is_finite()), "non-finite input features");
        self.graph
            .encode(self.model, features, features.len() / 80, self.language)
    }

    /// Returns allocation statistics for this instance since construction.
    pub fn memory_stats(&self) -> MemoryStats {
        let (scratch, resident, packed, grouped, prep) = self.graph.memory_stats();
        MemoryStats {
            scratch_high_water_bytes: scratch,
            resident_parameter_bytes: resident,
            packed_int4_matrices: packed,
            grouped_int8_matrices: grouped,
            weight_preparation_ns: prep,
        }
    }
}
