# DeNA distilled models

The local PDD converter uses the [v5 Q8_0 GGUF](README.md#model-provenance) for shared weights, the
tokenizer and metadata. It replaces the DiT with weights from
[DeNA PDD2](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step/tree/13233a00063cfd5fd7b8252fcc9a489771fba70e)
or [DeNA PDD4](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step/tree/a18e2a2f21398e3b870af86110804d551a6d216c).
Both checkpoints carry the [Aratako MIT notice](Irodori-TTS-MIT.txt).
The [DeNA distilled decoders](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder/tree/6f0939ff6f9b87319d0d813390e1b08f8cdf64b1)
use the same MIT notice and derive from Meta's DACVAE
([Apache-2.0](DACVAE-Apache-2.0.txt)). The 24 kHz Core ML conversions include
FP16 weights, phase-based upsampling and fixed-window inference.
