# Irodori-TTS v5 for Core ML

[モデルの出典と利用条件 / Sources and licenses](https://github.com/aki0912/irodori-ane/blob/main/licenses/README.md)

[**irodori-ane**](https://github.com/aki0912/irodori-ane) で日本語の音声を合成するための非公式な変換版です。Apple Silicon 搭載 Mac と iPhone を対象にしています。モデル名は v5-mf と v5、変換形式のバージョンは v4 です。

このリリースでは共通の `codec.ane.zip` を更新しました。12倍と10倍のアップサンプリングを FP16 の畳み込みと並べ替えに変えました。`mf.ane.zip` と `v5.ane.zip` は従来の [coreml-v4](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4) を使います。

## Mac で使う

macOS 15 以降の Apple Silicon 搭載 Mac で、Homebrew から CLI をインストールします。

```sh
brew install aki0912/tap/irodori-ane
irodori-ane setup
irodori-ane say "おはようございます。" -o hello.wav
```

0.2.0 をお使いの場合は `brew update` と `brew upgrade aki0912/tap/irodori-ane` の後に `irodori-ane setup` を実行します。最初のセットアップでは v5-mf と共通の復号器を取得します。v5 を追加する場合は `irodori-ane setup --model v5` を実行してください。CLI はダウンロード時に SHA-256 を照合し、端末で合成を試します。音声や入力文を送信する必要はありません。

## 配布ファイル

| ファイル | 用途 | 対応する Q8_0 モデル |
|---|---|---|
| `mf.ane.zip` | v5-mf の DiT、4ステップ | [v5-Small-MF-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/tree/6b7f6db8ff613a2c176af66abca74abef3164246) |
| `v5.ane.zip` | v5 の DiT、40ステップ | [v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF/tree/2ee8d8a2446038ea34ef09d55f5c0ad51251af33) |
| `codec.ane.zip` | 共通の音声復号器 | 上記のどちらでも使用可 |

ZIP にはコンパイル済み Core ML モデル（`.mlmodelc`）、対応する重みや入力形状を示す `manifest.json`、出典とライセンスを収録しています。[SHA256SUMS](https://github.com/aki0912/irodori-ane/releases/download/coreml-v4.1/SHA256SUMS) で各 ZIP を確認できます。テキスト処理などには別途 GGUF が必要です。これらの ZIP だけでは音声を合成できません。

## 変換方法と制約

Sakasegawa 氏が公開した GGUF を基に、12層の DiT を入力の長さ別の関数にまとめ、復号器の後半に畳み込みと PixelShuffle を用いました。Core ML のグラフは FP16 です。元の推論結果とは波形が異なります。実測値とテスト条件は [iPhone での測定記録](https://github.com/aki0912/irodori-ane/blob/main/docs/device.md) を参照してください。

iOS 18 以降、macOS 15 以降を対象にしています。すべての機種と OS の組み合わせでの動作は確認していません。コンパイル済みモデルを読み込めない場合は、[開発者向けの手順](https://github.com/aki0912/irodori-ane/blob/main/docs/development.md) で元の GGUF から変換できます。

## 声の利用とライセンス

Aratako 氏の Irodori-TTS と Semantic-DACVAE-Japanese-32dim のモデルカードは MIT を明記しています。復号器の元になった Meta DACVAE には Apache-2.0 が適用されます。モデルの再配布時には [NOTICE](https://github.com/aki0912/irodori-ane/blob/main/NOTICE) と [ライセンス一式](https://github.com/aki0912/irodori-ane/blob/main/licenses/README.md) を添えてください。

本人の明示的な同意なく声を複製したり、なりすましや誤情報の拡散に音声を使ったりしないでください。参照音声を指定しない場合でも実在の声に偶然似ることがあります。利用者は生成物の使用に責任を負います。[v5-mf](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と [v5](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) の利用上の制限と免責事項もご確認ください。
