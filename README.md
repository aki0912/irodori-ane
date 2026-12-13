# irodori-ane

Apple Silicon 搭載 Mac のターミナルで、日本語の文章を読み上げたり、WAV ファイルに保存したりできます。音声合成には [Irodori-TTS](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と Core ML を使います。モデルの準備が済めばオフラインで動作し、入力した文章や録音を外部に送信しません。

## Mac で読み上げる

macOS 15 以降の Apple Silicon 搭載 Mac と [Homebrew](https://brew.sh/ja/) が必要です。Python やモデル変換の作業は不要です。

```sh
brew install aki0912/tap/irodori-ane
irodori-ane setup
irodori-ane say "おはようございます。今日はいい天気ですね。"
```

初回の `setup` は、標準モデル **v5-mf** と共通の音声復号器をダウンロードします（計約 2.24 GB）。ファイルの SHA-256 を照合し、短い文を試しに合成します。`OK` が出たら、次回からは `say` だけで読み上げられます。初回は Core ML が実行の準備をするため、時間がかかることがあります。

### WAV に保存する

`-o` で保存先を指定すると、再生せずに 48 kHz、16 ビット、モノラルの WAV を書き出します。UTF-8 のテキストファイルや標準入力からも文章を渡せます。

```sh
irodori-ane say "こんにちは。" -o hello.wav
irodori-ane say --file message.txt -o message.wav
echo "そろそろ休憩しましょう。" | irodori-ane say
```

## モデルを選ぶ

| モデル | 用途 | 既定のステップ数 |
|---|---|---:|
| `v5-mf`（標準） | すばやく読み上げたいとき | 4 |
| `v5` | 声の高さや雰囲気を文章で指定したいとき | 40 |

両方とも録音を参照でき、`--instructions` で話し方を指定できます。声の特徴を説明する `--voice-caption` は v5 専用です。

```sh
irodori-ane setup --model v5
irodori-ane say --model v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" "明日の東京は晴れです。" -o forecast.wav
```

最初に両方を入れるには `irodori-ane setup --all` を実行します。必要なディスク容量は合計約 4.5 GB です。ダウンロードと展開には追加の空き容量が必要です。

### 自分の声を使う

自分で録音した `reference.wav` から声を登録すると、同じ声を何度も使えます。他の人の声を使うときは、必ず本人の明示的な同意を得てください。

```sh
irodori-ane voice reference.wav speaker.voice.gguf
irodori-ane say --voice speaker.voice.gguf "おかえりなさい。" -o greeting.wav
```

## 0.3.1 で短くなった待ち時間

同じ声と話し方で記事を続けて読むとき、前の文で計算した声や話し方の特徴を次の文にも使います。0.3.0 と 0.3.1 で、同じ声と「ゆっくり話す」を指定して、30 文の物語（約 109 秒分）を合成しました。

| 端末とモデル | 0.3.0 | 0.3.1 | 合成時間の短縮率 |
|---|---:|---:|---:|
| Mac（M3 Pro）・v5-mf | 6.08 秒 | **4.99 秒** | 17.9% |
| iPhone Duo・v5-mf | 5.90 秒 | **4.53 秒** | 23.3% |
| iPhone Duo・v5 | 24.49 秒 | **23.13 秒** | 5.6% |

同じ `IrodoriEngine` で準備用の 1 文を読んだ後、30 文の合成時間を合計しました。表は Mac で 6 組、iPhone で各 4 組測った中央値です。モデルの読み込みと再生時間は含みません。

声を指定しない場合の差は小さく、`say` を 1 文ずつ起動すると前の文の計算結果は引き継げません。[Mac の測定条件](docs/macos-performance.md)と [iPhone の測定条件](docs/device.md)には、最初の音声を受け取るまでの時間も掲載しています。

## 技術解説

[図解で読む、文章が声になるまで](docs/architecture.md)

「おはようございます。今日はいい天気ですね。」を例に、原版の `irodori-cpu` からどこを変えたかを説明します。12 層の計算をまとめる方法や、文の末尾まで波形を作る前に最初の音を渡せる理由を図で追えます。

## 動作確認と更新

| コマンド | 確認できること |
|---|---|
| `irodori-ane models` | モデルの保存先とインストール状況 |
| `irodori-ane doctor` | ファイルの SHA-256 と実際に合成できるかどうか |
| `irodori-ane bench` | 予備合成を1回行った後の3回の合成時間の中央値と、実時間に対する速度（RTFx） |
| `irodori-ane --help` | コマンドとオプションの一覧 |

`doctor` と `bench` は既定で v5-mf を使います。v5 だけを確認するには `--model v5`、両方を確認するには `--all` を付けます。複数の文章を続けて合成する場合、[worker](docs/development.md#同じ声で続けて読む) を起動しておくと、モデルを毎回読み込まずに済みます。

ダウンロードが中断したら、同じ `setup` コマンドで再開できます。破損したファイルがある場合は、エラーに表示されたファイルやフォルダを別の場所に移してから、もう一度実行してください。

### Homebrew で更新する

```sh
brew update
brew upgrade aki0912/tap/irodori-ane
irodori-ane --version
```

**0.3.0 でセットアップ済みなら、0.3.1 でも同じモデルを使えます。** 再ダウンロードは不要です。起動中の `worker` は再起動してください。

0.2.0 から更新する場合は、続けて `irodori-ane setup` を実行し、共通の復号器を更新します。v5 だけを使っている場合は `irodori-ane setup --model v5` を実行してください。追加のダウンロードは約 101 MB です。旧版の復号器はモデル保存先に `codec-before-0.3.0.ane` として残ります。

## 配布ファイルと開発資料

- [Homebrew tap](https://github.com/aki0912/homebrew-tap) で Mac 向け CLI を配布しています。
- GitHub Releases で[共通の復号器](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4.1)と[両モデルの DiT](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4) を配布しています。`setup` はこれらに加えて、Hugging Face から対応する [v5-mf](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF) または [v5](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) の Q8_0 GGUF を取得します。
- [開発ガイド](docs/development.md) では、ソースからのビルド、モデル変換、Swift での利用方法を説明しています。iOS 18 以降にも対応しています。
- [iPhone での測定結果](docs/device.md) には、合成速度、精度、測定条件を記録しています。

## ライセンスと声の利用

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) を基にしたプログラムは [Apache License 2.0](LICENSE) で配布しています。変更点と著作権表示は [NOTICE](NOTICE) をご覧ください。

Irodori-TTS のモデルは MIT ライセンスです。音声復号器の派生元には Apache License 2.0 が適用されます。再配布の際は [各モデルと Unicode データの出典、ライセンス、利用条件](licenses/README.md) をご確認ください。

生成した音声をなりすましや誤情報の拡散に使わないでください。録音を指定しなくても、実在する人の声に偶然似ることがあります。
