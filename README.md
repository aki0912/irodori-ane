# irodori-ane

Apple Silicon の Mac と iPhone で Irodori-TTS の日本語音声を合成します。[irodori-cpu](https://github.com/nyosegawa/irodori-cpu) をベースに、DiT の12層で繰り返す射影とフィードフォワード計算、音声の復号の大部分を Core ML に移しました。実行時は Python や GPU を必要としません。

| モデル名 | 既定のステップ数 | 参照音声 | 話し方の指示 | 声の説明文 |
|---|---:|---|---|---|
| `irodori-tts-v5-mf` | 4 | 可 | 可 | 不可 |
| `irodori-tts-v5` | 40 | 可 | 可 | 可 |

## 精度と速度

**RTFx は、1秒間に生成できる音声の秒数です。** iPhone Duo では、最適化版の v5-mf で1秒あたり約11秒分、v5 で約2秒分の音声を生成できました。

| 生成速度（RTFx） | CPU（Accelerate） | ANE 併用・初版 | ANE 併用・最適化版 |
|---|---:|---:|---:|
| v5-mf（4ステップ） | 4.33 | 4.84 | **10.99** |
| v5（40ステップ） | 0.80 | 1.48 | **2.00** |

上表は復号器を最適化した時点（`19ba2e1`、2スレッド）の比較です。両モデルの Q8_0 版で「おはようございます。今日はいい天気ですね。」（3.64秒）を合成しました。RTFx は音声の長さをウォームアップ後の合成時間（各5回の中央値）で割った値です。モデルの読み込み時間は除きました。ANE 併用の初版と最適化版は交互に測定し、CPU 列には同じ端末で別に測った初版の参考値を載せています。

| 演算精度 | CPU（Accelerate） | ANE 併用・初版 | ANE 併用・最適化版 |
|---|---|---|---|
| DiT の Q・K・V・ゲート射影と FFN | FP32 | FP16 | FP16 |
| 波形の復号 | FP32 | FP32 | FP16 と FP32 を併用 |

波形の復号では、8倍アップサンプリングを FP16 にすると初版との波形の差が大きくなったため、この処理は CPU で FP32 のまま実行します。最適化版の波形 SNR は、ANE 併用の初版を基準に **v5-mf で45.08 dB、v5 で46.63 dB** でした。値が高いほど初版の波形に近く、発音の正しさや声の自然さはこの値だけでは判断できません。

### 分割復号で再生を始められるまでの時間

iPhone Duo で9.24秒の音声を生成したときの中央値です。最初の PCM が届くと、その部分から再生キューに渡せます。

| モデル | 従来の一括合成 | 最初の PCM | 分割時の合成完了 | 分割時の RTFx |
|---|---:|---:|---:|---:|
| v5-mf | 722 ms | **511 ms** | 731 ms | 12.64 |
| v5 | 5,291 ms | **5,081 ms** | 5,323 ms | 1.74 |

最初の PCM が届くまでの時間は v5-mf で約29%、v5 で約4%短縮しました。全文の合成にはそれぞれ約1.3%、約0.6%長くかかりました。v5-mf で測った比較アプリのピークメモリは約1,012 MiB から759 MiB に減りました。3種類の文章で両モデルを各5回比較し、すべて従来版と波形が一致しました。

この表ではアプリの既定値（6スレッド）を使い、従来版 `4f7a9ba` と交互に測りました。最初の PCM は C++ のコールバックで測定し、再生機器の遅延は含みません。

[測定条件、合成時間の範囲、試聴用 WAV の保存先と再現手順](docs/device.md)

## Mac で読み上げる

初めてクローンした場合は、先に[新しい環境で準備する](#新しい環境で準備する)の手順を実行してください。モデルと実行ファイルは Git 管理の対象外です。準備が済んだらプロジェクトのルートで次のコマンドを実行します。

```sh
build/irodori-ane say irodori-tts-v5-mf --text "おはようございます。今日はいい天気ですね。" --seed 42 -o mf.wav
build/irodori-ane say irodori-tts-v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" --text "明日の東京は晴れです。" -o v5.wav
```

出力は 48 kHz、16 ビット、モノラルの WAV です。自分の録音や利用許可のある録音から声を登録すると、両モデルで再利用できます。

```sh
build/irodori-ane voice reference.wav speaker.voice.gguf
build/irodori-ane say irodori-tts-v5-mf --voice speaker.voice.gguf --text "[笑い]こんにちは。" -o greeting.wav
```

繰り返し合成する場合は `worker` を起動したままにします。標準入力に1行ずつ JSON を送り、`chunk` の `pcm` を Base64 から復号して順に連結します。プロトコルは [irodori-cpu の worker](https://github.com/nyosegawa/irodori-cpu/blob/77d1ee09444ff7900011f0d9044e9a7ae2ef1104/docs/worker.md) と同じです。

```sh
echo '{"type":"synthesize","id":"1","voice":"none","text":"こんにちは。","seed":42}' | \
  build/irodori-ane worker irodori-tts-v5-mf
```

## 新しい環境で準備する

macOS 15 以降、Apple Silicon、Xcode、CMake 3.24 以降、uv を使います。次の手順では `SPEECH_MODEL_DIR` を未設定にし、Q8_0 の GGUF と変換結果を `models` に置きます。共通の復号器を含めた2モデルの合計は約 4.4 GB です。変換中は別途作業領域が必要です。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0
cmake --build build -j 2
build/irodori-ane pull irodori-tts-v5-mf irodori-tts-v5
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/python tools/export.py models/mf.gguf
.venv/bin/python tools/export.py models/v5.gguf
.venv/bin/python tools/export_codec.py models/mf.gguf
```

初回の `pull` は参照元と同じリビジョンの GGUF を取得し、SHA-256 を検証します。変換には Core ML Tools と Xcode を使います。推論時には元の GGUF と対応する `.ane` フォルダの両方が必要です。

既存の変換済みモデルを使う場合は、実行ファイルの更新後に、変換手順の最後の `tools/export_codec.py` だけを実行します。入力には `models/v5.gguf` も使えます。生成される `models/codec.ane`（約101 MiB）は両モデルで共通です。`mf.ane`、`v5.ane` と同じ階層に置くと CLI、worker、Swift で自動的に使われます。すでに起動している worker は再起動してください。`codec.ane` がなければ復号は CPU で動きます。復号器のチェックサムや入出力の形状が合わない場合は読み込み時にエラーになります。

- 独自の配置では、モデル名の代わりに GGUF のパスを指定できます。`--ane DIR` で変換先を選べます。
- `--cpu` で比較用の Accelerate 版を選べます。Core ML の設定は CPU と Neural Engine の併用です。実際の割り当ては OS が決めます。
- 変換結果が不足している場合や GGUF と一致しない場合、既定のコマンドはエラーを返します。異なるタイル幅を試すときは `tools/export.py --tile 64 --output models/experiment.ane models/mf.gguf` のように別の出力先を使います。
- `SPEECH_MODEL_DIR` を指定した場合や `:f16` を選んだ場合は、speech.cpp のキャッシュ形式を使います。`pull` が表示したパスを変換に渡してください。実機検証は Q8_0 で行いました。

## Swift から合成する

iOS 18 以降の iPhone または macOS 15 以降の Apple Silicon Mac を対象に、このディレクトリを Xcode のローカルパッケージとして追加します。アプリのターゲットに `IrodoriANE` をリンクします。GGUF と `.ane` ディレクトリは階層を保って端末に配置します。パッケージに重みは含まれません。

```swift
import Foundation
import IrodoriANE

func readAloud(models: URL) throws -> Data {
    let engine = try IrodoriEngine(
        modelURL: models.appendingPathComponent("mf.gguf"),
        bundleURL: models.appendingPathComponent("mf.ane")
    )
    return try engine.synthesize(text: "おはようございます。", voiceURL: nil,
                                 caption: nil, instructions: nil, seed: 42)
}
```

戻り値はモノラル Float32 の生 PCM です。サンプルレートは `engine.sampleRate` で取得します。`voiceURL` は `.voice.gguf` を指します。`caption` は参照音声を指定しない v5 で使えます。初期化と合成は同期処理なので、メインスレッドの外で実行します。複数の文を読むときは同じインスタンスを再利用してください。

### 参照音声を登録する

WAV から再利用できる声を作るには、メインスレッドの外で次の処理を一度実行します。出力先には新しいファイル名を指定してください。

```swift
try IrodoriEngine.makeVoice(modelURL: models.appendingPathComponent("mf.gguf"),
                            referenceURL: recordingURL, destinationURL: voiceURL)
```

次の合成から、保存した `.voice.gguf` の URL を `synthesize` または `stream` の `voiceURL` に渡します。声の作成には GGUF 内のエンコーダーを使います。同じコーデックを持つモデル間で声を共有できます。自分の声か使用許可を得た録音を使い、変換データも録音と同様に管理してください。

### 再生用の PCM を順に受け取る

`stream` を使うと、全文のサンプリングが終わった後、復号できた部分から再生キューに渡せます。既存の `synthesize` でも復号時のメモリ使用量が減ります。モデルの再変換は不要です。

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

この例では、Swift タスクのキャンセルを合成開始時、サンプリングの各ステップの前と終了時、PCM を渡す前後に確認します。実行中の Core ML の処理は完了まで待ちます。キャンセル時は `CocoaError.userCancelled` が返ります。受け取り済みの音声も止める場合は、アプリ側で再生キューを空にします。

## 検証する

```sh
ctest --test-dir build --output-on-failure
build/ane-check models/mf.gguf models/mf.ane
build/ane-check models/v5.gguf models/v5.ane
.venv/bin/python tests/smoke.py
swift test -c release -j 2
```

`ane-check` は最初と最後の層で、タイル境界を3行超える入力を使い、射影と FFN を GGUF 側の計算と照合します。`codec.ane` があれば、1フレームの入力と分割が必要な33フレームの入力についても CPU 復号と比較します。`smoke.py` は v5 の声の説明文、声の登録、v5-mf のタグと指示、エラー後の worker の応答を確認します。

## 出典

元のコードと変更点は [NOTICE](NOTICE)、ライセンスは [LICENSE](LICENSE) を参照してください。モデルの利用条件は [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と [v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) のモデルカードを確認してください。
