# irodori-ane 開発ガイド

[Mac でのインストールと基本操作](../README.md) ・ [原版との違いを図で読む](architecture.md) ・ [iPhone での検証](device.md)

Apple Silicon の Mac と iPhone で Irodori-TTS の日本語音声を合成します。[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) をベースに、DiT の12層をまとめた計算と、音声の復号の大部分を Core ML に移しました。実行時は Python や GPU を必要としません。

| モデル名 | 既定のステップ数 | 参照音声 | 話し方の指示 | 声の説明文 |
|---|---:|---|---|---|
| `pdd2`（標準） | 2 | 可 | 可 | 可 |
| `pdd4` | 4 | 可 | 可 | 可 |
| `irodori-tts-v5-mf` | 4 | 可 | 可 | 不可 |
| `irodori-tts-v5` | 40 | 可 | 可 | 可 |

開発版 0.5.0 の [PDD2・PDD4の変換手順と実測値](pdd.md)は別ページにまとめました。指定を省くと標準のPDD2とw384 W8A16、`--mode high` を指定するとv5-mfとw768 W8A16を使います。どちらも24 kHzです。

## Core ML モデルの量子化と共通復号器

モデルを個別に指定した 48 kHz の v5-mf と v5 は同じ `codec.ane` を使います。0.4.0（`coreml-v4.2`）では、12層 DiT（`mf.ane` / `v5.ane`）と共通復号器（`codec.ane`）の両方で、既定の重み形式を **W8A16（チャネル単位の対称 INT8 重み + FP16 活性化）** に切り替えました。さらに `v5.ane` には参照音声・話し方指定時の短文向けバッチ形状（`B=3` / `B=4`、`S=64`）を追加しています。

手元のモデルを変換し直す場合は、古い `.ane` フォルダを別の場所に退避してから変換スクリプトを実行します。FP16 版が必要な場合は `--weights fp16` を指定できます。

```sh
.venv/bin/python tools/export.py models/mf.gguf
.venv/bin/python tools/export.py models/v5.gguf
.venv/bin/python tools/export_codec.py models/mf.gguf
```

`export_codec.py` は `models/v5.gguf` からも変換できます。12倍と10倍の転置畳み込みを FP16 の畳み込みと並べ替えに置き換え（`"upsampling": "phase"`）、通常畳み込み26層の重みを INT8 量子化して `manifest.json` に `"weight_precision": "int8"` を記録します（`conv_out` と転置畳み込み2層は FP16 のまま）。従来の FP16 版 `.ane` バンドルも引き続き読み込めます。Homebrew 版では 0.4.0 の `setup` が `coreml-v4.2` を取得し、0.2.0 / 0.3.0 の既知バンドルを自動で置き換えます。

## 初期の v4 の精度と速度

**RTFx は、1秒間に生成できる音声の秒数です。** iPhone Duo で3.64秒の音声を生成したとき、v4 変換モデルの v5-mf は実時間の約20倍、v5 は約6倍の速度でした。

| モデル | 前版の合成完了 | v4 の合成完了 | 速度比 | v4 の最初の PCM | v4 の RTFx |
|---|---:|---:|---:|---:|---:|
| v5-mf（4ステップ） | 307 ms | **179 ms** | 1.71倍 | **132 ms** | **20.31** |
| v5（40ステップ） | 1,638 ms | **582 ms** | 2.82倍 | **534 ms** | **6.26** |

2026年12月13日、Q8_0、参照音声なし、seed 42、6スレッドで「おはようございます。今日はいい天気ですね。」を合成しました。各5回の中央値で、モデル読み込み、WAV 保存、再生機器の遅延は含みません。前版には、以前に測定した分割復号版の保存済み実測値を使いました。前版は温度状態 `fair`、今回は `nominal` の別測定なので、温度や測定時刻の差も速度比に影響している可能性があります。

v4 の DiT は attention と正規化を含む12層を FP16 の Core ML グラフにまとめ、入力の長さに合わせて関数を選びます。復号器も FP16 を使い、8倍アップサンプリングを畳み込みと PixelShuffle に置き換えました。テキスト処理や条件の準備、一部の復号処理には CPU の FP32 演算を使います。Core ML の設定は CPU と Neural Engine の併用で、実際の割り当ては OS が決めます。

短文から長文まで両モデルの計30回で、非有限値、無音、クリッピングはありませんでした。ただし前版と波形は一致せず、今回の保存済み16ビット WAV の波形 SNR は v5-mf で17.95〜26.67 dB、v5 で9.89〜22.10 dBでした。今回の音声の試聴と主観的な品質比較は未実施です。v5 の短文は初回に Core ML の読み込みエラーが起き、再試行で完了しました。

[短文・長文を含む測定結果、精度の比較、旧版の記録と再現手順](device.md)

## Mac で読み上げる

初めてクローンした場合は、先に[新しい環境で準備する](#新しい環境で準備する)の手順を実行してください。モデルと実行ファイルは Git 管理の対象外です。準備が済んだらプロジェクトのルートで次のコマンドを実行します。

```sh
build/irodori-ane say irodori-tts-v5-mf --text "おはようございます。今日はいい天気ですね。" --seed 42 -o mf.wav
build/irodori-ane say irodori-tts-v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" --text "明日の東京は晴れです。" -o v5.wav
```

出力は 48 kHz、16 ビット、モノラルの WAV です。自分の録音や利用許可のある録音から声を登録すると、両モデルで再利用できます。

```sh
build/irodori-ane voice --model v5-mf reference.wav speaker.voice.gguf
build/irodori-ane say irodori-tts-v5-mf --voice speaker.voice.gguf --text "[笑い]こんにちは。" -o greeting.wav
```

### 同じ声で続けて読む

繰り返し合成する場合は `worker` を起動したままにします。標準入力に1行ずつ JSON を送り、`chunk` の `pcm` を Base64 から復号して順に連結します。プロトコルは [irodori-cpu の worker](https://github.com/nyosegawa/irodori-cpu/blob/77d1ee09444ff7900011f0d9044e9a7ae2ef1104/docs/worker.md) と同じです。

```sh
build/irodori-ane worker irodori-tts-v5-mf --add-voice speaker=speaker.voice.gguf <<'EOF'
{"type":"synthesize","id":"1","voice":"speaker","text":"少しずつ解説していきます。","instructions":"ゆっくり話す","seed":42}
{"type":"synthesize","id":"2","voice":"speaker","text":"最初のページを開いてください。","instructions":"ゆっくり話す","seed":42}
EOF
```

`worker` をモデル名なしで起動すると標準モード、`worker --mode high` では高音質モードになります。どちらも `ready` の `model.sample_rate` は 24000 です。上記のように v5-mf を直接指定した場合は 48000 です。

`worker` は起動時に `--add-voice` で指定した声を読み込みます。声ファイルを差し替えたら再起動してください。0.4.0 以降では、2文目の話し方が同じなら、1文目で計算した話し方の特徴量も再利用します。

## 新しい環境で準備する

標準・高音質モードだけを使う場合は [README のセットアップ](../README.md#mac-で読み上げる)を参照してください。以下は従来のモデルも含めて変換し、テストを実行する場合の手順です。

macOS 15 以降、Apple Silicon、Xcode、CMake 3.24 以降、uv を使います。次の手順では `SPEECH_MODEL_DIR` と `IRODORI_MODEL_DIR` を未設定にし、Q8_0 の GGUF と変換結果を `models` に置きます。従来の 48 kHz 用 2 モデルだけで約 3.83 GB が必要です。変換中は別途作業領域が必要です。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build build -j 2
build/irodori-ane pull irodori-tts-v5-mf irodori-tts-v5
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/python tools/export.py models/mf.gguf
.venv/bin/python tools/export.py models/v5.gguf
.venv/bin/python tools/export_codec.py models/mf.gguf
.venv/bin/python tools/prepare_pdd.py --mode standard --output models
.venv/bin/python tools/prepare_pdd.py --mode high --output models
.venv/bin/python tools/prepare_pdd.py --model pdd4 --output models
.venv/bin/python tools/prepare_pdd.py --decoder w384 --weights fp16 --output models
```

`tools/prepare_pdd.py --mode high` はデコーダーだけを作ります。上で変換した `mf.gguf` と `mf.ane` を組み合わせて使います。`setup --mode high` はこの2点も用意します。

Homebrew 版の `setup` でモデルを導入済みの場合、モデル名を指定すると導入済みのファイルを優先します。自分で変換したモデルの検証には `build/irodori-ane say models/mf.gguf "こんにちは。"` のように GGUF を直接指定してください。

初回の `pull` は参照元と同じリビジョンの GGUF を取得し、SHA-256 を検証します。変換には Core ML Tools と Xcode を使います。推論時には元の GGUF と対応する `.ane` フォルダの両方が必要です。

旧形式から v4 に更新するときは、実行ファイルを更新し、`models` 内の `mf.ane`、`v5.ane`、`codec.ane` を別の場所に退避してから、上の変換コマンド3つを再実行してください。変換ツールは異なる形式のフォルダを上書きしません。既存の GGUF はそのまま使えます。従来の v1〜v3 DiT と v2〜v3 復号器も読み込めますが、上表の速度は v4 の結果です。

生成される `models/codec.ane`（約 53 MiB）は両モデルで共通、`models/mf.ane` は約 258 MiB、`models/v5.ane` は約 261 MiB です（いずれも既定の W8A16）。`codec.ane` の入力には `models/v5.gguf` も使えます。`mf.ane`、`v5.ane` と同じ階層に置くと CLI、worker、Swift で自動的に使われます。すでに起動している worker は再起動してください。`codec.ane` がなければ復号は CPU で動きます。復号器のチェックサムや入出力の形状が合わない場合は読み込み時にエラーになります。

v4 の DiT がまとめて処理できる入力は最大512フレーム、条件は最大256トークンです。用意された形状に収まらない場合は CPU 側の DiT 計算に戻るため、長い音声や参照音声などの条件によって速度が変わります。FP16 重みで比較したい場合は `tools/export.py --weights fp16` または `tools/export_codec.py --weights fp16` を指定します。

- 独自の配置では、モデル名の代わりに GGUF のパスを指定できます。`--ane DIR` で変換先を選べます。
- `--cpu` で比較用の Accelerate 版を選べます。Core ML の設定は CPU と Neural Engine の併用です。実際の割り当ては OS が決めます。
- 変換結果が不足している場合や GGUF と一致しない場合、既定のコマンドはエラーを返します。異なるタイル幅を試すときは `tools/export.py --tile 64 --output models/experiment.ane models/mf.gguf` のように別の出力先を使います。
- `SPEECH_MODEL_DIR` を指定した場合や `:f16` を選んだ場合は、speech.cpp のキャッシュ形式を使います。`pull` が表示したパスを変換に渡してください。実機検証は Q8_0 で行いました。

## Swift から合成する

iOS 18 以降の iPhone または macOS 15 以降の Apple Silicon Mac を対象に、このディレクトリを Xcode のローカルパッケージとして追加します。アプリのターゲットに `IrodoriANE` をリンクします。GGUF と `.ane` ディレクトリは階層を保って端末に配置します。パッケージに重みは含まれません。

```swift
import Foundation
import IrodoriANE

func readAloud(models: URL, mode: IrodoriMode = .standard) throws -> Data {
    let engine = try IrodoriEngine(directoryURL: models, mode: mode)
    return try engine.synthesize(text: "おはようございます。", voiceURL: nil,
                                 caption: nil, instructions: nil, seed: 42)
}
```

標準は `try IrodoriEngine(directoryURL: models)`、高音質は `try IrodoriEngine(directoryURL: models, mode: .high)` で初期化します。各モードで必要なファイルを同じディレクトリに置きます。

| モード | GGUF | DiT | 24 kHz デコーダー |
|---|---|---|---|
| 標準 | `pdd2.gguf` | `pdd2.ane` | `w384-24k-w8a16.ane` |
| 高音質 | `mf.gguf` | `mf.ane` | `w768-24k-w8a16.ane` |

ファイルを個別指定する `init(modelURL:bundleURL:)` と `init(modelURL:bundleURL:decoderURL:)` も使えます。v5-mf を個別指定してデコーダーを省くと従来の 48 kHz で合成します。

戻り値はモノラル Float32 の生 PCM です。サンプルレートは `engine.sampleRate` で取得します。`voiceURL` は `.voice.gguf` を指します。`caption` は参照音声を指定しない PDD2、PDD4、v5 で使えます。初期化と合成は同期処理なので、メインスレッドの外で実行します。

複数の文を続けて読むときは、同じ `IrodoriEngine` を使ってください。0.4.0 以降では、登録した声、声の説明、話し方の特徴量をエンジンごとにそれぞれ直近の1件だけ保持します。たとえば `instructions` だけを変えると、声の特徴量はそのまま使えます。声ファイルは毎回検査するので、同じパスに別の声を保存しても変更を検出できます。

開発版では、初めて使う長さの文で待ち時間を減らすために、`try engine.preload(maxBranches: 2, shouldCancel: { Task.isCancelled })` で v4 の DiT 関数を先読みできます。引数には一度に処理するブランチ数の上限を指定します。v5-mf は1、標準の v5 は2、声や話し方などを指定した v5 は最大4です。読み込んだ関数はエンジンが保持するため、メモリ使用量が増えます。

先読みは呼び出し元のスレッドで実行するので、画面や合成とは別のキューで呼び出してください。合成に必要な関数の読み込みが進行中なら、その関数の準備が済むまで待ちます。`shouldCancel` が真を返すと次の関数を読み込む前に終了します。先読みだけでは音声の合成や復号は行いません。

本文の特徴量と音声は毎回生成します。[Mac](macos-performance.md) と [iPhone Duo](device.md) で、最初の音声が届くまでと合成完了までを別々に測りました。

### 参照音声を登録する

WAV から再利用できる声を作るには、メインスレッドの外で次の処理を一度実行します。出力先には新しいファイル名を指定してください。

```swift
try IrodoriEngine.makeVoice(modelURL: models.appendingPathComponent("pdd2.gguf"),
                            referenceURL: recordingURL, destinationURL: voiceURL)
```

高音質モードだけを用意した場合は `mf.gguf` を指定します。次の合成から、保存した `.voice.gguf` の URL を `synthesize` または `stream` の `voiceURL` に渡します。声の作成には GGUF 内のエンコーダーを使います。同じコーデックを持つモデル間で声を共有できます。自分の声か使用許可を得た録音を使い、変換データも録音と同様に管理してください。

### 再生用の PCM を順に受け取る

`stream` を使うと、全文のサンプリングが終わった後、復号できた部分から再生キューに渡せます。既存の `synthesize` でも分割復号を使います。分割出力 API 自体は従来の変換モデルでも使えます。v4 最適化の導入には上記の再変換が必要です。

```swift
func streamSpeech(_ text: String, engine: IrodoriEngine,
                  enqueue: (Data) -> Void) throws {
    try engine.stream(text: text, voiceURL: nil, caption: nil,
                      instructions: nil, seed: 42,
                      shouldCancel: { Task.isCancelled },
                      receive: enqueue)
}
```

合成とコールバックは呼び出し元のスレッドで動きます。メインスレッド以外で呼び、`enqueue` ではデータをキューに入れてすぐに戻ります。同じエンジンで次の合成が終わるのをコールバック内で待つと処理が進みません。短い入力や `codec.ane` がない場合は一括で届くことがあります。

v5とv5-mfで合成ごとにステップ数を変えるには、上の `stream` の `seed: 42,` の後に `steps: 20,` などを追加します。省略するか `0` を渡すと、モデルの既定値を使います。ステップ数を減らすと合成は速くなりますが、声や抑揚が変わる場合があります。

この例では、Swift タスクのキャンセルを合成開始時、サンプリングの各ステップの前と終了時、PCM を渡す前後に確認します。実行中の Core ML の処理は完了まで待ちます。キャンセル時は `CocoaError.userCancelled` が返ります。受け取り済みの音声も止める場合は、アプリ側で再生キューを空にします。

## 検証する

```sh
ctest --test-dir build --output-on-failure
.venv/bin/python tests/export_codec.py
build/ane-check models/mf.gguf models/mf.ane
build/ane-check models/v5.gguf models/v5.ane
build/ane-check models/pdd2.gguf models/pdd2.ane
build/ane-check models/pdd4.gguf models/pdd4.ane
.venv/bin/python tests/export_pdd.py
.venv/bin/python tests/pdd.py
.venv/bin/python tests/mf_decoders.py
.venv/bin/python tests/smoke.py
.venv/bin/python tests/cli.py --synthesis
swift test -c release -j 2
```

`ane-check` は v4 では37フレームの入力で12層の DiT 出力を CPU 側の計算と照合し（`v5.ane` に短文 `B=3` バケットがある場合は `dit.full.b3` も照合）、文章を切り替えたときの条件の更新と、条件が形状の上限を超えた場合の CPU 計算も確認します。従来の変換モデルでは層ごとの射影や FFN を確認します。`codec.ane` があれば、24フレームの境界前後を含む1〜257フレームの15通りの入力で CPU 復号と比較し、分割出力と一括出力の一致や最初の PCM を返すまでの推論回数も確認します（W8A16 / FP16 に応じた精度基準を自動適用）。`smoke.py` は v5 の声の説明文、声の登録、v5-mf のタグと指示、エラー後の worker の応答を確認します。

## 配布用ファイルを作る

### CLI をパッケージ化する

`CMakeLists.txt` のプロジェクトバージョンを更新し、Release ビルドと上記のテストを終えてから実行します。

```sh
build/irodori-ane --version
tools/package_cli.sh
(cd build-release && shasum -a 256 -c irodori-ane-0.4.0-macos-arm64.tar.gz.sha256)
```

`tools/package_cli.sh` は、CLI のバージョンをファイル名に使います。実行ファイルとライセンス一式をまとめたアーカイブと SHA-256 を `build-release` に出力します。既定はアドホック署名です。Developer ID で署名する場合は `SIGN_IDENTITY` を指定してください。Apple への公証申請は行いません。

### モデルも更新する場合

両モデルの変換とテストを終えたら、プロジェクトのルートで実行します。

```sh
.venv/bin/python tools/package_models.py
```

このコマンドは Python 3.11 以降で動きます。`build-release/models` にモデル別の ZIP と `SHA256SUMS` を作成します。ZIP と中身のハッシュが `tools/bundles.inc` と異なる場合は処理を中断します。新しいモデルを配布する場合は、内容を確認してから `--update-pins` でハッシュを更新し、`tools/setup.cpp` の配布先を新しいタグに変更して CLI を再ビルドしてください。公開済みの ZIP を置き換えると、旧版の CLI で検証に失敗します。

0.4.0 では `coreml-v4.2` に `mf.ane.zip`、`v5.ane.zip`、`codec.ane.zip` と `SHA256SUMS` を掲載します。旧版の `codec.ane` を含むフォルダ（または ZIP）と新しい `build-release/models-v4.2` を使うと、新規導入、自動更新と再実行をオフラインで検証できます。

```sh
.venv/bin/python tests/upgrade.py build/irodori-ane previous/codec.ane.zip build-release/models-v4.2 models/mf.gguf
```

## 出典

元のコードと変更点は [NOTICE](../NOTICE)、ライセンスは [LICENSE](../LICENSE) を参照してください。モデルの利用条件は [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と [v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) のモデルカードを確認してください。
