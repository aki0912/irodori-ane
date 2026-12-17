# Mac 版 CLI の使い方

初回の準備と基本操作は [README](../README.md#mac-で読み上げる) にまとめています。[Homebrew 版](#homebrew-版のインストールと更新)を使う場合は、例の `build/irodori-ane` を `irodori-ane` に読み替えてください。

## 動作を確認する

| コマンド | 確認できること |
|---|---|
| `build/irodori-ane models` | モデルの保存先とインストール状況 |
| `build/irodori-ane doctor` | モデルの整合性と実際に合成できるかどうか |
| `build/irodori-ane bench` | 合成時間の中央値と、1 秒間に生成できる音声の秒数（RTFx） |
| `build/irodori-ane --help` | コマンドとオプションの一覧 |

`doctor` と `bench` は標準モードを使います。高音質モードの確認には `--mode high` を付けます。`bench` は予備合成を 1 回行い、続く 3 回の中央値を表示します。

```sh
build/irodori-ane doctor --mode high
build/irodori-ane bench --mode high
```

必要なモデルがない場合は、画面に表示される `setup` コマンドを実行してください。`setup --all`、`doctor --all`、`bench --all` の対象は、従来の 48 kHz 版の v5-mf と v5 です。

## モデルを個別に指定する

従来の 48 kHz 版も使えます。モデルや復号器を個別に選ぶときは `--mode` を省きます。高音質モードの `v5-mf` と、下の 48 kHz 版では復号器が異なります。

```sh
build/irodori-ane setup --model v5-mf
build/irodori-ane say --model v5-mf "こんにちは。" -o original.wav
build/irodori-ane setup --model v5
build/irodori-ane say --model v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" "明日の東京は晴れです。" -o forecast.wav
```

`--model pdd2` は標準モードと同じ構成です。[PDD4 の準備と FP16 版の使い方](pdd.md#macで準備する)も参照してください。

## Homebrew 版のインストールと更新

[Homebrew 版 0.5.0](https://github.com/aki0912/homebrew-tap) は macOS 15 以降の Apple Silicon Mac に対応しています。初めて使う場合は次のコマンドでインストールします。

```sh
brew install aki0912/tap/irodori-ane
```

### 旧版から更新する場合

```sh
brew update
brew upgrade aki0912/tap/irodori-ane
irodori-ane --version
```

起動中の `worker` は再起動してください。従来の 48 kHz 版を使い続けるには、`irodori-ane say --model v5-mf "こんにちは。"` のようにモデルを指定します。

### モデルを準備する

新規インストールと旧版からの更新のどちらでも、新しいモードの初回セットアップには Xcode、インターネット接続と数 GB の空き容量が必要です。uv で Python 3.11 と変換用のパッケージを用意し、Mac 上でモデルを変換します。

```sh
brew install uv
req="$(brew --prefix irodori-ane)/share/irodori-ane/requirements.txt"
uv run --no-project --python 3.11 --with-requirements "$req" irodori-ane setup
irodori-ane say "こんにちは。"
```

高音質モードも使う場合は、次のコマンドで追加します。

```sh
req="$(brew --prefix irodori-ane)/share/irodori-ane/requirements.txt"
uv run --no-project --python 3.11 --with-requirements "$req" irodori-ane setup --mode high
irodori-ane say --mode high "こんにちは。" -o high.wav
```

セットアップ後の読み上げには Python もネット接続も不要です。

## 従来の 48 kHz 版の配布ファイル

GitHub Releases の [coreml-v4.2](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4.2) で従来の 48 kHz 版の DiT と共通の復号器を配布しています。従来版のセットアップではこれらに加えて、Hugging Face から対応する [v5-mf](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF) または [v5](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) の Q8_0 GGUF を取得します。
