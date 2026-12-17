# irodori-ane

Apple Silicon 搭載の Mac と iPhone で、日本語の文章を読み上げます。モデルを準備すれば、文章や録音を外部に送らずに Core ML で音声を合成できます。

## モードを選ぶ

開発版 0.5.0 では、どちらのモードも 24 kHz のモノラル音声を生成します。

- **標準**（PDD2 + w384 W8A16）は速さとメモリの節約を重視します。指定を省くか、`--mode standard` を使います。
- **高音質**（v5-mf + w768 W8A16）は登録した声の再現性を重視します。`--mode high` で選べます。

### 合成時間と生成速度

| 端末 | モード・実装 | 声の指定なし（音声 3.64 秒） | 登録した声（音声 3.88 秒） |
|---|---|---:|---:|
| Mac M3 Pro | 標準 | 62.9 ms（**57.9 倍速**） | 108.2 ms（**35.9 倍速**） |
| Mac M3 Pro | 高音質 | 120.0 ms（30.3 倍速） | 201.3 ms（19.3 倍速） |
| Mac M3 Pro | 原版 irodori-cpu（v5-mf） | 65.83 秒（0.055 倍速） | 未計測 |
| Mac M3 Pro | 原版 irodori-cpu（v5） | 234.16 秒（0.016 倍速） | 未計測 |
| iPhone Duo | 標準 | 57.0 ms（**63.9 倍速**） | 89.7 ms（**43.3 倍速**） |
| iPhone Duo | 高音質 | 90.8 ms（40.1 倍速） | 149.4 ms（26.0 倍速） |

倍速は「生成した音声の長さ ÷ 合成時間」です。合成時間はモデルの読み込みと再生を除いた中央値です。原版は 48 kHz 出力で、PDD2 には対応していません。[測定条件とメモリ使用量・声の再現性の比較](docs/benchmarks.md)

## Mac で読み上げる

開発版には macOS 15 以降の Apple Silicon Mac、Xcode、CMake 3.24 以降、uv が必要です。[Homebrew 版 0.4.0](docs/cli.md#homebrew-版のインストールと更新) は従来の 48 kHz 版で、モードの切り替えには対応していません。

### 初回のセットアップ

リポジトリのルートで実行します。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build build -j 2
uv venv --python 3.11
uv pip install -r requirements.txt
source .venv/bin/activate
build/irodori-ane setup
build/irodori-ane say "おはようございます。今日はいい天気ですね。"
```

`setup` はモデルをダウンロードし、Mac で Core ML 形式に変換して短文を合成します。変換には数 GB の空き容量が必要です。`OK` が出たら、以降の読み上げに Python は不要です。

### 高音質で読み上げる

高音質モードを追加するには、初回だけ Python 環境を有効にして `setup --mode high` を実行します。高音質だけを使う場合は、上の手順の最後の 2 行を省けます。

```sh
source .venv/bin/activate
build/irodori-ane setup --mode high
build/irodori-ane say --mode high "おはようございます。今日はいい天気ですね。"
```

次の読み上げで `--mode high` を省くと標準モードに戻ります。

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

高音質モードだけを準備した場合は、声の登録にも `voice --mode high` を使います。続けて何文も読むときは [`worker` で同じモデルを使い回せます](docs/development.md#同じ声で続けて読む)。

## Swift と iPhone で使う

`models` は、モデルを置いたディレクトリの URL です。標準モードでは `mode` を省略できます。

```swift
import IrodoriANE

let engine = try IrodoriEngine(directoryURL: models, mode: .high)
```

再生時には `engine.sampleRate` を使ってください。[必要なファイルと Swift での合成手順](docs/development.md#swift-から合成する)

## 関連資料

- [CLI の動作確認、モデルの個別指定、Homebrew 版の更新](docs/cli.md)
- [開発ガイド](docs/development.md)（ビルド、モデル変換、iOS 18 以降での使い方）
- [図解で読む、文章が声になるまで](docs/architecture.md)
- [Mac と iPhone の実験結果](docs/benchmarks.md)（原版 irodori-cpu、PyTorch、Core ML の比較を含む）

## ライセンスと声の利用

[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) を基にしたプログラムは [Apache License 2.0](LICENSE) で配布しています。変更点と著作権表示は [NOTICE](NOTICE) をご覧ください。

Irodori-TTS のモデルは MIT ライセンスです。音声復号器の派生元には Apache License 2.0 が適用されます。[DeNA のモデルと蒸留デコーダーの出典](licenses/DeNA.md)も掲載しています。再配布の際は [各モデルと Unicode データの出典、ライセンス、利用条件](licenses/README.md) をご確認ください。

生成した音声をなりすましや誤情報の拡散に使わないでください。録音を指定しなくても、実在する人の声に偶然似ることがあります。
