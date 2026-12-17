# irodori-ane

Apple Silicon 搭載の Mac と iPhone で、日本語の文章を音声に変換します。モデルを準備すれば、入力した文章や録音を外部に送らず、Core ML でオフライン合成できます。

## 標準モードと高音質モード

開発版 0.5.0 は、指定を省くと **PDD2 + w384 W8A16** で読み上げます。登録した声の再現性を重視するときは **`--mode high`** を付けてください。どちらも 24 kHz、モノラルです。

| モード | 指定 | モデルとデコーダー | Mac M3 Pro | iPhone Duo |
|---|---|---|---:|---:|
| 標準 | 省略または `--mode standard` | PDD2 + w384 W8A16（2 ステップ） | **108.2 ms** | **89.7 ms** |
| 高音質 | `--mode high` | v5-mf + w768 W8A16（4 ステップ） | 201.3 ms | 149.4 ms |

同じ録音から登録した声で「おはようございます。今日はいい天気ですね。」を読み上げたときの合成時間です。出力は 3.88 秒で、モデルの読み込みと再生を除いた各 21 回の中央値を掲載しています。録音と合成音声の話者特徴量の類似度は、3 文の平均で高音質モードが上回りました。発音の自然さは文によっても変わります。

[標準モードの速度とメモリ使用量](docs/pdd.md#pdd2でw384をw8a16に量子化した効果) ・ [高音質モードの声の再現性](docs/mf-w8.md) ・ [デコーダー別の比較](docs/mf-decoders.md)

## Mac で読み上げる

### ソースから開発版を準備する

macOS 15 以降の Apple Silicon Mac で、Xcode、CMake 3.24 以降、uv を使います。リポジトリのルートで実行してください。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build build -j 2
uv venv --python 3.11
uv pip install -r requirements.txt
source .venv/bin/activate
build/irodori-ane setup
build/irodori-ane say "おはようございます。今日はいい天気ですね。"
```

初回の `setup` は標準モードの重みを取得し、Mac で Core ML 形式に変換して短文を合成します。変換中は数 GB の作業領域が必要です。`OK` が出たら、以降の読み上げに Python は不要です。

### 高音質で読み上げる

高音質モードを追加するときも、初回は上で作った Python 環境を有効にします。高音質だけを使う場合は標準モードのセットアップを省けます。

```sh
source .venv/bin/activate
build/irodori-ane setup --mode high
build/irodori-ane say --mode high "おはようございます。今日はいい天気ですね。"
```

`--mode` はコマンドごとに指定します。次の実行で省略すると標準に戻ります。必要なモデルがない場合は、対応する `setup` コマンドが表示されます。

### WAV に保存する

`-o` で保存先を指定すると、再生せずに 16 ビットの WAV を書き出します。UTF-8 のファイルや標準入力も使えます。

```sh
build/irodori-ane say "こんにちは。" -o hello.wav
build/irodori-ane say --mode high --file message.txt -o message.wav
echo "そろそろ休憩しましょう。" | build/irodori-ane say
```

### 自分の声を使う

自分の録音か、本人から声の複製について明示的な同意を得た録音を使ってください。一度登録した声は両モードで共用できます。

```sh
build/irodori-ane voice reference.wav speaker.voice.gguf
build/irodori-ane say --voice speaker.voice.gguf "おかえりなさい。" -o standard.wav
build/irodori-ane say --mode high --voice speaker.voice.gguf "おかえりなさい。" -o high.wav
```

高音質モードだけを準備した場合は、登録にも `voice --mode high` を使います。連続合成する場合は `worker` または `worker --mode high` で起動し、モデルを使い回せます。[登録した声で続けて読む例](docs/development.md#同じ声で続けて読む)もご覧ください。

### モデルを個別に指定する

従来の 48 kHz 版も使えます。モデルや復号器を個別に選ぶときは `--mode` を省きます。高音質モードの `v5-mf` と、下の 48 kHz 版では復号器が異なります。

```sh
build/irodori-ane setup --model v5-mf
build/irodori-ane say --model v5-mf "こんにちは。" -o original.wav
build/irodori-ane setup --model v5
build/irodori-ane say --model v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" "明日の東京は晴れです。" -o forecast.wav
```

`--model pdd2` は標準モードと同じ構成です。[PDD4 の準備と FP16 版の使い方](docs/pdd.md#macで準備する)も参照してください。

### Homebrew 版を使う場合

既存の Homebrew 版 0.4.0 は `v5-mf`（48 kHz）が標準です。上記のモード切り替えには開発版を使ってください。

```sh
brew install aki0912/tap/irodori-ane
irodori-ane setup
irodori-ane say "おはようございます。今日はいい天気ですね。"
```

## Swift と iPhone で使う

```swift
import IrodoriANE

let standard = try IrodoriEngine(directoryURL: models)
let high = try IrodoriEngine(directoryURL: models, mode: .high)
```

`models` は使用するモードのファイルを置いたローカルディレクトリの URL です。実際のアプリでは使うモードのエンジンを作り、再生には `engine.sampleRate` を使ってください。[必要なファイルと Swift の使用例](docs/development.md#swift-から合成する)

## どれくらい速くなったか（本家 PyTorch・変更前との比較）

同じ標準文「おはようございます。今日はいい天気ですね。」（音声 3.64 秒、参照音声なし、seed 42）を合成した実測値です。RTFx は 1 秒間に生成できる音声の秒数を表します。モデルの読み込みと再生機器の遅延は含みません。

### Mac での合成時間

Apple M3 Pro では、4 モデルとも Core ML 版が最速でした。この表はモデルを個別指定した過去の比較です。PDD の Core ML 版は FP16 の復号器を使いました。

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
| `irodori-ane doctor` | モデルの整合性と実際に合成できるかどうか |
| `irodori-ane bench` | 予備合成を1回行った後の3回の合成時間の中央値と、実時間に対する速度（RTFx） |
| `irodori-ane --help` | コマンドとオプションの一覧 |

開発版では `build/irodori-ane doctor` と `build/irodori-ane bench` も標準モードを使います。高音質はそれぞれに `--mode high` を付けます。`setup --all`、`doctor --all`、`bench --all` の対象は、従来の配布モデル 2 種（48 kHz の v5-mf と v5）です。

### Homebrew で更新する

```sh
brew update
brew upgrade aki0912/tap/irodori-ane
irodori-ane setup
```

Homebrew 版 0.4.0 に 0.2.0 / 0.3.0 から更新する場合、`irodori-ane setup` が `mf.ane` と `codec.ane` を新しい W8A16 版（`coreml-v4.2`、約 284 MB）へ自動で置き換えます。v5 も導入している場合は `irodori-ane setup --all`（約 524 MB）、v5 だけを使っている場合は `irodori-ane setup --model v5` を実行してください。既存の GGUF はそのまま使えます。起動中の `worker` は再起動してください。

## 配布ファイルと開発資料

- [Homebrew tap](https://github.com/aki0912/homebrew-tap) で Mac 向け CLI を配布しています。
- GitHub Releases の [coreml-v4.2](https://github.com/aki0912/irodori-ane/releases/tag/coreml-v4.2) で従来の 48 kHz 版の DiT と共通の復号器を配布しています。従来版のセットアップではこれらに加えて、Hugging Face から対応する [v5-mf](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF) または [v5](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) の Q8_0 GGUF を取得します。
- [DeNA のモデルと蒸留デコーダーの出典](licenses/DeNA.md)
- [開発ガイド](docs/development.md) では、ソースからのビルド、モデル変換、Swift での利用方法を説明しています。iOS 18 以降にも対応しています。
- [iPhone での測定結果](docs/device.md) には、合成速度、精度、測定条件を記録しています。

## ライセンスと声の利用

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) を基にしたプログラムは [Apache License 2.0](LICENSE) で配布しています。変更点と著作権表示は [NOTICE](NOTICE) をご覧ください。

Irodori-TTS のモデルは MIT ライセンスです。音声復号器の派生元には Apache License 2.0 が適用されます。再配布の際は [各モデルと Unicode データの出典、ライセンス、利用条件](licenses/README.md) をご確認ください。

生成した音声をなりすましや誤情報の拡散に使わないでください。録音を指定しなくても、実在する人の声に偶然似ることがあります。
