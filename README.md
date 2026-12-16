# irodori-ane

Apple Silicon 搭載 Mac のターミナルで、日本語の文章を読み上げたり、WAV ファイルに保存したりできます。音声合成には [Irodori-TTS](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と Core ML を使います。モデルの準備が済めばオフラインで動作し、入力した文章や録音を外部に送信しません。

## 開発版 0.5.0 で高速に読み上げる

DeNAの蒸留モデルを使う `pdd2` と `pdd4` を追加しました。3.64秒の音声を作るのにかかった時間は、次のとおりです。読み込み後に1回予備合成を行い、5回の中央値を比較しました。

| 端末 | v5-mf（48 kHz） | pdd2（24 kHz） | pdd4（24 kHz） |
|---|---:|---:|---:|
| Mac M3 Pro | 144.9 ms | **65.5 ms** | 121.5 ms |
| iPhone Duo | 129.6 ms | **61.3 ms** | 95.7 ms |

PDDを使うには、ソースからビルドし、Macでモデルを変換します。[準備手順、Swiftでの使い方、最初の音声が届くまでの時間](docs/pdd.md)をご覧ください。以下のHomebrew版では従来どおり `v5-mf` が標準です。

## Mac で読み上げる

macOS 15 以降の Apple Silicon 搭載 Mac と [Homebrew](https://brew.sh/ja/) が必要です。Python やモデル変換の作業は不要です。

```sh
brew install aki0912/tap/irodori-ane
irodori-ane setup
irodori-ane say "おはようございます。今日はいい天気ですね。"
```

初回の `setup` は、標準モデル **v5-mf** と共通の音声復号器をダウンロードします（計約 1.93 GB）。ファイルの SHA-256 を照合し、短い文を試しに合成します。`OK` が出たら、次回からは `say` だけで読み上げられます。初回は Core ML が実行の準備をするため、時間がかかることがあります。

### WAV に保存する

`-o` で保存先を指定すると、再生せずに 48 kHz、16 ビット、モノラルの WAV を書き出します。UTF-8 のテキストファイルや標準入力からも文章を渡せます。

```sh
irodori-ane say "こんにちは。" -o hello.wav
irodori-ane say --file message.txt -o message.wav
echo "そろそろ休憩しましょう。" | irodori-ane say
```

## Homebrew 版のモデルを選ぶ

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

最初に両方を入れるには `irodori-ane setup --all` を実行します。必要なディスク容量は合計約 3.83 GB です。ダウンロードと展開には追加の空き容量が必要です。

### 自分の声を使う

自分で録音した `reference.wav` から声を登録すると、同じ声を何度も使えます。他の人の声を使うときは、必ず本人の明示的な同意を得てください。

```sh
irodori-ane voice reference.wav speaker.voice.gguf
irodori-ane say --voice speaker.voice.gguf "おかえりなさい。" -o greeting.wav
```

## どれくらい速くなったか（本家 PyTorch・変更前との比較）

同じ標準文「おはようございます。今日はいい天気ですね。」（音声 3.64 秒、参照音声なし、seed 42）を合成した実測値です。RTFx は 1 秒間に生成できる音声の秒数を表します。モデルの読み込みと再生機器の遅延は含みません。

### Mac での合成時間

Apple M3 Pro では、4 モデルとも Core ML 版が最速でした。PDD の Core ML 版は、冒頭の端末別比較のあとに PyTorch 版と一緒に測り直しました。

| モデル | 原版 irodori-cpu | 0.5.0 CPU（Accelerate） | PyTorch CPU | PyTorch MPS | 0.5.0 Core ML |
|---|---:|---:|---:|---:|---:|
| `v5-mf` | 65,825.5 ms | 1,003.1 ms | 1,680.5 ms | 942.4 ms | **144.9 ms** |
| `v5` | 234,161.3 ms | 5,048.6 ms | 6,417.8 ms | 2,952.0 ms | **571.4 ms** |
| `pdd2` | 非対応 | 821.6 ms | 595.0 ms | 287.3 ms | **64.9 ms** |
| `pdd4` | 非対応 | 1,001.4 ms | 860.7 ms | 405.6 ms | **123.7 ms** |

- [原版の irodori-cpu](https://github.com/nyosegawa/irodori-cpu/tree/77d1ee09444ff7900011f0d9044e9a7ae2ef1104) は Apple Silicon では汎用 C++ で動きます。x86 向けの高速化は使えません。表の 0.5.0 CPU は `irodori-ane --cpu` と同じ実装です。
- `v5-mf` と `v5` はすべて 48 kHz です。**PDD は PyTorch と Core ML が 24 kHz、Accelerate が 48 kHz** で、復号器も異なります。

[計測条件と CPU 版の再現手順](docs/macos-performance.md) ・ [PDD の短文・長文の比較](docs/pdd.md#macで公式のpytorch版とcore-ml版を比較)

### iPhone Duo: 変更前（CPU のみ）から 0.4.0 への変化

| モデル | 変更前（CPU のみ） | ANE 初版 | 0.4.0 | 最初の PCM（0.4.0） | CPU 比 |
|---|---:|---:|---:|---:|---:|
| `v5-mf`（4 ステップ） | 840 ms（RTFx 4.3） | 676 ms | **105 ms（RTFx 34.6）** | **60 ms** | **約 8.0 倍** |
| `v5`（40 ステップ） | 4,541 ms（RTFx 0.8） | 2,311 ms | **468 ms（RTFx 7.8）**\* | **389 ms** | **約 9.7 倍** |

- 変更前は Accelerate を使う CPU 実行（2 スレッド）、0.4.0 は Core ML（ANE 併用・6 スレッド）で別時期に測定した中央値です。
- \* `v5` の 468 ms は W8A16 の DiT と旧 v4 復号器（FP16）での実測値です。`coreml-v4.2` の W8A16 復号器（v4.1 ベース）ではさらに復号時間が短縮されます。
- 9.24 秒の長文（`v5-mf`・0.4.0）は **240.5 ms**（最初の PCM **119.4 ms**、**RTFx 38.4**）で生成できます。

### 0.4.0 の主な改良（W8A16 量子化・短文バッチ最適化）

0.4.0（Core ML バンドル `coreml-v4.2`）では、12 層 DiT と共通復号器の重みをチャネル単位の INT8 に量子化（W8A16、活性化は FP16）し、`v5.ane` に参照音声・話し方指定時の短文向けバッチ形状（`B=3` / `B=4`）を追加しました。

- **モデルサイズを約半分に削減**: `mf.ane`（513 → **258 MiB**）、`v5.ane`（515 → **261 MiB**）、`codec.ane`（105 → **53 MiB**）。
- **FP16 モデル（0.3.0）からの短縮（iPhone Duo、同条件ペア比較）**:
  - `v5`（40 ステップ、参照音声なし）: 短文 347.8 → **275.3 ms（-20.8%）**、中文 533.3 → **467.6 ms（-12.3%）**、長文 1,043.6 → **941.7 ms（-9.8%）**。
  - 共通復号器（FP16 → W8A16、`v5-mf`）: 復号時間が **-3.8% 〜 -4.7%** 短縮（3.64 秒の音声が 107.7 → **105.2 ms**、9.24 秒が 248.7 → **240.5 ms**）。
  - `v5` 短文の参照音声指定（3 ブランチ）: 346.9 → **299.9 ms（-13.5%）**。

詳細な比較条件と品質検証は [iPhone での測定結果](docs/device.md) に記録しています。

### 連続読み上げの待ち時間短縮

同じ声と話し方で記事を続けて読むとき、前の文で計算した声や話し方の特徴を次の文にも使います。同じ FP16 モデルを使って、同じ声と「ゆっくり話す」で 30 文の物語（合計 108.72 秒、約 1 分 49 秒）を合成し、0.3.0 と比較した結果です。

| 端末とモデル | 0.3.0 | 0.4.0（FP16 モデル） | 合成時間の短縮率 |
|---|---:|---:|---:|
| Mac（M3 Pro）・v5-mf | 6.08 秒 | **4.99 秒** | 17.9% |
| iPhone Duo・v5-mf | 5.90 秒 | **4.53 秒** | 23.3% |
| iPhone Duo・v5 | 24.49 秒 | **23.13 秒** | 5.6% |

同じ `IrodoriEngine` で準備用の 1 文を読んだ後、30 文の合成時間を合計しました。表は Mac で 6 組、iPhone で各 4 組測った中央値です。モデルの読み込みと再生時間は含みません。

声を指定しない場合の差は小さく、`say` を 1 文ずつ起動すると前の文の計算結果は引き継げません。[Mac の測定条件](docs/macos-performance.md)と [iPhone の測定条件](docs/device.md)には、最初の音声を受け取るまでの時間も掲載しています。

## 技術解説

[図解で読む、文章が声になるまで](docs/architecture.md)

「おはようございます。今日はいい天気ですね。」を例に、原版の `irodori-cpu` からどこを変えたかを説明します。12 層の計算をまとめる方法、重みを INT8 に量子化してサイズを半減する仕組み、文の末尾まで波形を作る前に最初の音を渡せる理由を図で追えます。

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
irodori-ane setup
```

0.2.0 / 0.3.0 から更新する場合、`irodori-ane setup` が `mf.ane` と `codec.ane` を新しい W8A16 版（`coreml-v4.2`、約 284 MB）へ自動で置き換えます。v5 も導入している場合は `irodori-ane setup --all`（約 524 MB）、v5 だけを使っている場合は `irodori-ane setup --model v5` を実行してください。既存の GGUF はそのまま使えます。起動中の `worker` は再起動してください。

## 配布ファイルと開発資料

- [Homebrew tap](https://github.com/aki0912/homebrew-tap) で Mac 向け CLI を配布しています。
- GitHub Releases の [coreml-v4.2](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4.2) で両モデルの DiT と共通の復号器を配布しています。`setup` はこれらに加えて、Hugging Face から対応する [v5-mf](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF) または [v5](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) の Q8_0 GGUF を取得します。
- [開発ガイド](docs/development.md) では、ソースからのビルド、モデル変換、Swift での利用方法を説明しています。iOS 18 以降にも対応しています。
- [iPhone での測定結果](docs/device.md) には、合成速度、精度、測定条件を記録しています。

## ライセンスと声の利用

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) を基にしたプログラムは [Apache License 2.0](LICENSE) で配布しています。変更点と著作権表示は [NOTICE](NOTICE) をご覧ください。

Irodori-TTS のモデルは MIT ライセンスです。音声復号器の派生元には Apache License 2.0 が適用されます。再配布の際は [各モデルと Unicode データの出典、ライセンス、利用条件](licenses/README.md) をご確認ください。

生成した音声をなりすましや誤情報の拡散に使わないでください。録音を指定しなくても、実在する人の声に偶然似ることがあります。
