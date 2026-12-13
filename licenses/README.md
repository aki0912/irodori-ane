# Third-party materials

The program is distributed under Apache-2.0. The root `LICENSE` retains the
copyright notice and license text from irodori-cpu. The model weights and
Unicode data use the separate notices below. Keep this directory and the root
`NOTICE` with distributed source archives, CLI packages, and converted model
archives as applicable.

| Material | License text | Source |
|---|---|---|
| Irodori-TTS v5-Small and v5-Small-MF | [MIT](Irodori-TTS-MIT.txt) | Aratako, distributed through the pinned GGUF revisions below |
| Semantic-DACVAE-Japanese-32dim | [MIT](Irodori-TTS-MIT.txt) | [Aratako model card](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/blob/47376ee24834d7a05a48ebabfe3cde29b3c5e214/README.md) |
| Meta DACVAE, from which the codec derives | [Apache-2.0](DACVAE-Apache-2.0.txt) | [Official DACVAE license](https://github.com/facebookresearch/dacvae/blob/main/LICENSE) |
| Unicode normalization data, version 15.0.0 | [Unicode License v3](Unicode.txt) | [Unicode terms](https://www.unicode.org/copyright.html) and [Unicode 15.0 data notice](https://www.unicode.org/Public/15.0.0/ucd/ReadMe.txt) |

## Model provenance

The runtime catalog pins the following GGUF revisions. Their checksums bind a
converted Core ML bundle to the matching GGUF file.

| Model | GGUF repository and revision | Original checkpoint revision |
|---|---|---|
| v5-mf | [sakasegawa/Irodori-TTS-v5-Small-MF-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/tree/6b7f6db8ff613a2c176af66abca74abef3164246), `6b7f6db8ff613a2c176af66abca74abef3164246` | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/tree/add78d8687cf8b99808ca79adf2212e1c3ee2aa6), `add78d8687cf8b99808ca79adf2212e1c3ee2aa6` |
| v5 | [sakasegawa/Irodori-TTS-v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF/tree/2ee8d8a2446038ea34ef09d55f5c0ad51251af33), `2ee8d8a2446038ea34ef09d55f5c0ad51251af33` | [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small/tree/c3d7e80b0a139367c55c366b1b66106fed10ba06), `c3d7e80b0a139367c55c366b1b66106fed10ba06` |

Both GGUF conversions contain the codec from
[Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/tree/47376ee24834d7a05a48ebabfe3cde29b3c5e214)
at `47376ee24834d7a05a48ebabfe3cde29b3c5e214`. Its model card identifies the
codec as MIT-licensed and derived from Meta's DACVAE. The pinned GGUF repositories
include the MIT and Apache-2.0 texts reproduced here without modification.

The Irodori MIT text was obtained from
[the pinned v5-mf LICENSE-MIT](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/blob/6b7f6db8ff613a2c176af66abca74abef3164246/LICENSE-MIT).
It is identical to the pinned v5 text. The codec's Apache text was obtained from
[the same revision's LICENSE-APACHE-2.0](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/blob/6b7f6db8ff613a2c176af66abca74abef3164246/LICENSE-APACHE-2.0).
The Unicode text was obtained from [Unicode's official license](https://www.unicode.org/license.txt).

## Voice use

The upstream model cards include ethical restrictions and disclaimers in addition
to their MIT license declaration. Use a person's voice only with that person's
explicit consent. Do not use generated speech for deceptive impersonation,
misinformation, or misleading deepfakes. Voices generated without a reference
may happen to resemble a real person. Users are responsible for their use of the
output, and the upstream developers disclaim liability for misuse.

Read the full wording in the pinned
[v5-mf model card](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/blob/6b7f6db8ff613a2c176af66abca74abef3164246/README.md#license-and-ethical-restrictions)
and [v5 model card](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF/blob/2ee8d8a2446038ea34ef09d55f5c0ad51251af33/README.md#license-and-ethical-restrictions).
These notices describe the upstream materials and do not replace their terms.
