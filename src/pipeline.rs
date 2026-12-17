use anyhow::{Context, Result};

pub trait AudioModel {
    fn transcribe(&mut self, samples: &[f32], sample_rate: u32) -> Result<String>;
}

pub fn prepare_audio(samples: Vec<f32>, sample_rate: u32, target_rate: u32) -> Result<Vec<f32>> {
    let samples = if sample_rate == target_rate {
        samples
    } else {
        crate::audio::resample(&samples, sample_rate, target_rate)
            .context("failed to resample audio")?
    };
    if samples.is_empty() {
        anyhow::bail!("no audio samples after decoding/resampling");
    }
    Ok(samples)
}

pub fn transcribe<M: AudioModel>(
    model: &mut M,
    samples: &[f32],
    sample_rate: u32,
) -> Result<String> {
    let text = model
        .transcribe(samples, sample_rate)
        .context("failed to transcribe audio")?;
    if text.trim().is_empty() {
        anyhow::bail!("model returned empty transcription");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Result<String>);
    impl AudioModel for Fake {
        fn transcribe(&mut self, _: &[f32], _: u32) -> Result<String> {
            self.0
                .as_ref()
                .map(Clone::clone)
                .map_err(|error| anyhow::anyhow!("{error}"))
        }
    }

    #[test]
    fn prepares_matching_and_resampled_audio() {
        assert_eq!(prepare_audio(vec![1.0], 16_000, 16_000).unwrap(), vec![1.0]);
        assert!(prepare_audio(vec![1.0; 32], 48_000, 16_000).is_ok());
        assert!(prepare_audio(Vec::new(), 16_000, 16_000).is_err());
    }

    #[test]
    fn validates_transcriptions_and_propagates_errors() {
        assert_eq!(
            transcribe(&mut Fake(Ok("hello".into())), &[0.0], 16_000).unwrap(),
            "hello"
        );
        assert!(transcribe(&mut Fake(Ok(" ".into())), &[0.0], 16_000).is_err());
        assert!(transcribe(&mut Fake(Err(anyhow::anyhow!("offline"))), &[0.0], 16_000).is_err());
    }
}
