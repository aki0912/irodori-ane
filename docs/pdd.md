# PDDで日本語を24 kHzの音声にする

0.5.0の標準モードはPDD2とw384 W8A16です。高音質モード（`--mode high`）ではv5-mfとw768 W8A16を使います。どちらも24 kHzで出力します。

モデルを個別に選ぶ場合は、DeNAの[2ステップ版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)と[4ステップ版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step)を使えます。どちらも[蒸留デコーダー](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder)で音声を復号します。使用した重みの配布元とライセンスは[モデルの出典](../licenses/DeNA.md)をご覧ください。

| 選び方 | モデル | デコーダー | 出力 |
|---|---|---|---|
| 待ち時間を短くする | `pdd2` | w384-24k-w8a16 | 24 kHz |
| 4ステップで生成し、大きいデコーダーを使う | `pdd4` | w768-24k | 24 kHz |
| 48 kHzの出力を使う | `--model v5-mf`、`--model v5` | 従来の共通デコーダー | 48 kHz |

## 3.64秒の音声を作るのにかかった時間

この節のPDD2とPDD4は量子化前のFP16版です。2026年12月17日、同じ端末で測り直したところ、**PDD2の合成速度はv5-mfの約2.21倍（Mac）、約2.12倍（iPhone）** でした。下表の「最初のPCM」は、合成開始から再生用の最初の音声データを受け取るまでの時間です。RTFxは1秒で生成できる音声の秒数です。

| 端末 | モデル | 合成完了 | 最初のPCM | 全文の復号時間 | RTFx |
|---|---|---:|---:|---:|---:|
| Mac M3 Pro | pdd2 | 65.5 ms | 43.4 ms | 27.0 ms | 55.6 |
| | pdd4 | 121.5 ms | 65.8 ms | 69.7 ms | 30.0 |
| | v5-mf | 144.9 ms | 66.7 ms | 91.8 ms | 25.1 |
| | v5 | 571.4 ms | 496.3 ms | 88.0 ms | 6.4 |
| iPhone Duo | pdd2 | 61.3 ms | 49.0 ms | 15.3 ms | 59.4 |
| | pdd4 | 95.7 ms | 64.7 ms | 38.4 ms | 38.0 |
| | v5-mf | 129.6 ms | 65.8 ms | 74.8 ms | 28.1 |
| | v5 | 529.9 ms | 467.2 ms | 77.8 ms | 6.9 |

「おはようございます。今日はいい天気ですね。」を参照音声なし、seed 42で合成しました。各モデルで1回予備合成を行い、続く5回の中央値を項目ごとに求めました。モデルの読み込み、WAVの保存、再生機器の遅延は含みません。iPhoneでのPDD2とPDD4の初期化には、実行計画の取得も含めてそれぞれ11.7秒と11.5秒かかりました。連続して読むときは同じエンジンを使い回してください。

MacはmacOS 27.2.1で12スレッド、iPhone DuoはiOS 27.3で6スレッドです。両端末ともReleaseビルドで、PDD2、v5-mf、PDD4、v5の順に測りました。従来版のCore MLモデルには配布版の `coreml-v4.2` を使いました。iPhoneの温度状態はv5だけが `fair`、ほかは `nominal` でした。

PDDでは生成ステップ、復号器、出力レートが変わります。表の速度比にはこれらすべての影響が含まれます。24 kHz版で扱える周波数は12 kHz未満です。標準文は試聴し、iPhoneで測った20回の音声に無音、非有限値、クリッピングがないことを確認しました。多様な話者での自然さや読み間違いの頻度は評価していません。

### Macで短文と長文を読み上げた場合

同じ条件で `bench --runs 5 --text` に次の文を渡しました。各欄は合成完了までの時間で、括弧内は最初のPCMが届くまでの時間です。

| 入力と音声の長さ | pdd2 | pdd4 | v5-mf |
|---|---:|---:|---:|
| 短文（1.16秒） | 37.5 ms（37.5 ms） | 59.1 ms（59.1 ms） | 71.7 ms（49.4 ms） |
| 長文（9.24秒） | 150.4 ms（82.5 ms） | 302.6 ms（126.0 ms） | 325.5 ms（126.8 ms） |

短文は「ありがとう。」、長文は「電車が到着するまで、あと少し時間があります。窓の外には、雪をかぶった山が見えました。」です。短文は29フレームで、PDDでは一度に全文を復号できます。この短文ではPDD4の合成はv5-mfより早く終わりましたが、最初のPCMは約10 ms遅く届きました。

## PDD2でw384をW8A16に量子化した効果

**iPhoneで容量とメモリを節約するならW8A16版が向いています。** デコーダーの容量は28.0 MiBから14.2 MiBになり、登録した声で合成した直後のメモリ使用量は約14 MiB減りました。Macではメモリ使用量に明確な差はありませんでした。合成時間の差は両端末とも小さく、起動ごとに速いほうが入れ替わりました。

### 登録した声での速度とメモリ

30秒の録音から登録した声で「おはようございます。今日はいい天気ですね。」を読み上げました。出力は全構成で3.88秒です。時間の単位はms、メモリの単位はMiBです。

| 端末 | w384 | 最初の音声 | 合成完了 | うち復号 | 合成直後 | プロセスのピーク |
|---|---|---:|---:|---:|---:|---:|
| Mac M3 Pro | FP16 | 83.2 | 109.8 | 31.6 | 134.8 | 144.3 |
| Mac M3 Pro | W8A16 | 83.1 | 108.2 | 30.6 | 135.5 | 145.1 |
| iPhone Duo | FP16 | 75.2 | 90.5 | 18.3 | 1044.3 | 1049.1 |
| iPhone Duo | W8A16 | 74.7 | 89.7 | 18.0 | 1030.3 | 1035.0 |

合成直後は出力を保持した時点の `phys_footprint` です。ピークは各プロセスで参照なしと3件の参照音声をすべて試した後の `ledger_phys_footprint_peak` で、3回の起動の中央値です。iPhoneのピークはFP16で1048.4〜1049.6 MiB、W8A16で1034.8〜1036.0 MiBでした。OSによってメモリの集計方法が異なるため、同じ端末の中で比較してください。

参照音声なしでは、同じ文の出力は3.64秒でした。

| 端末 | w384 | 最初の音声（ms） | 合成完了（ms） | 合成直後（MiB） |
|---|---|---:|---:|---:|
| Mac M3 Pro | FP16 | 44.7 | 66.6 | 70.0 |
| Mac M3 Pro | W8A16 | 42.5 | 62.9 | 69.7 |
| iPhone Duo | FP16 | 47.2 | 59.4 | 415.3 |
| iPhone Duo | W8A16 | 45.1 | 57.0 | 402.5 |

### 声の再現性と発音

録音とは別の3文を合成し、[前回と同じWeSpeakerの評価方法](mf-w8.md#測定条件と限界)で、参照音声と合成音声の話者特徴量のコサイン類似度を求めました。1に近いほど声の特徴が似ています。

| 実録音から合成した文 | Mac FP16 | Mac W8A16 | iPhone FP16 | iPhone W8A16 |
|---|---:|---:|---:|---:|
| 標準文 | 0.7275 | 0.7181 | 0.7087 | 0.7026 |
| サ行が多い文 | 0.5472 | 0.5703 | 0.5519 | 0.5520 |
| 長文 | 0.7454 | 0.7501 | 0.7510 | 0.7571 |
| **3文の平均** | **0.6734** | **0.6795** | **0.6705** | **0.6705** |

標準文では両端末でわずかに下がり、長文ではわずかに上がりました。FP16版とW8A16版の出力同士の類似度は3文平均でMacが0.9974、iPhoneが0.9985でした。6組の実効音量差はいずれも0.064 dB未満です。比較用にv5で作った2声でも同じ3文を合成したところ、参照との類似度の平均はMacで0.8254から0.8293、iPhoneで0.8281から0.8276に変わりました。

実録音を使った12本を聴いた範囲では、量子化による声質の変化や新たなノイズは感じませんでした。「白いシャツの袖をそっと」のサ行や、長文の「あと少し」はどちらも明瞭でした。実録音は1件で、複数人によるブラインド評価は行っていません。話者特徴量だけでは発音や自然さの優劣は判断できません。

### 測定方法

2026年12月17日にmacOS 27.2.1（12スレッド）とiOS 27.3（6スレッド）でReleaseビルドを使いました。PDD2のDiT、2ステップ、seed 42、24 kHz出力を固定し、w384の重みだけを変えました。W8A16版では最終出力層をFP16に保ち、他の畳み込みの重みを出力チャンネルごとにINT8に量子化しました。活性値はFP16です。

各構成を別プロセスで3回起動し、2周目は実行順を逆にしました。参照なしと実録音のそれぞれで1回予備合成してから7回計測し、合計21回の中央値を項目ごとに求めました。モデルの読み込み、声の登録と読み込み、WAV保存、再生時間は含みません。温度状態は全計測の前後でnominalでした。

各端末24本のWAVは同じ条件で3周ともバイト単位で一致し、無音やPCMの上下限に達したサンプルはありませんでした。FP16版は[前回のPDD2](mf-w8.md#pdd2pdd4v5-と比較する)の出力とも一致しました。

## 原版の irodori-cpu と比較する

[Macの比較表](benchmarks.md#mac-での合成時間)では、原版の `irodori-cpu` と、このプロジェクトでApple向けに高速化した `--cpu` を別々に掲載しています。原版が対応するのは `v5-mf` と `v5` です。PDDを `--cpu` で実行すると、従来の48 kHz復号器を使います。次の表では、同じ24 kHzの復号器を使うPyTorch版とCore ML版を比較します。

## Macで公式のPyTorch版とCore ML版を比較

Apple M3 Proで標準文を合成したところ、**Core ML版はPyTorchのMPS版に比べてPDD2で4.43倍、PDD4で3.28倍**の速さでした。どちらも短い文ほど倍率が大きくなりました。

| モデル | 入力 | PyTorch CPU | PyTorch MPS | Core ML | Core ML / CPU | Core ML / MPS |
|---|---|---:|---:|---:|---:|---:|
| pdd2 | 短文 | 488.8 ms | 227.1 ms | 34.5 ms | 14.17倍 | 6.58倍 |
| pdd2 | 標準文 | 595.0 ms | 287.3 ms | 64.9 ms | 9.17倍 | 4.43倍 |
| pdd2 | 長文 | 858.8 ms | 414.8 ms | 154.3 ms | 5.59倍 | 2.70倍 |
| pdd4 | 短文 | 595.1 ms | 307.1 ms | 59.0 ms | 10.09倍 | 5.21倍 |
| pdd4 | 標準文 | 860.7 ms | 405.6 ms | 123.7 ms | 6.96倍 | 3.28倍 |
| pdd4 | 長文 | 1,421.8 ms | 679.7 ms | 312.2 ms | 4.57倍 | 2.19倍 |

時間はテキストの処理から全文の音声データがそろうまでの中央値です。音声の長さは短文が1.16秒、標準文が3.64秒でした。長文だけは自動で予測した長さがPyTorchで9.20秒、Core MLで9.24秒と1フレーム異なるため、速度比は各実装のRTFxから求めました。

2026年12月17日、macOS 27.2.1で上記の3文を使い、Core ML版も改めて計測しました。各条件につき予備合成1回のあと5回ずつ測りました。いずれも12スレッド、参照音声なし、seed 42で、PDD2にはw384-24k、PDD4にはw768-24kを使いました。モデルの読み込み、透かしの付与、WAVの保存、再生時間は含みません。

PyTorch版は[公式のIrodori-TTS](https://github.com/Aratako/Irodori-TTS/tree/671c62b078acc6477662488d12da8e5814029e45)に、DeNAが公開したPDDの生成コードと24 kHzの蒸留デコーダーを組み合わせました。Python 3.12.7とPyTorch 2.10.0で変換前の重みを読み込み、生成と復号をともにCPUまたはMPSに指定してFP32で実行しました。MPSでは計測の前後にGPUの処理完了を待ちました。

Core ML版はReleaseビルドの `irodori-ane 0.5.0` で、Q8_0のGGUF、重みを8ビットに量子化したDiT、FP16の復号器を使いました。速度比には計算精度や復号方法の違いも含まれます。音質の優劣は評価していません。

## Macで準備する

1. [開発ガイド](development.md#新しい環境で準備する)に従ってCLIとPython 3.11の環境を用意します。PDDだけを使う場合、従来版のCore ML変換は省けます。
2. プロジェクトのルートで次のコマンドを実行します。各モデルの変換中は約4.75 GBの元の重みと作業領域が必要です。変換後の容量は各モデル約2 GBです。
3. `doctor` で動作を確かめ、`say` でWAVに保存します。PDD4を使う場合は、下の `pdd2` をすべて `pdd4` に替えてください。

```sh
build/irodori-ane pull v5
.venv/bin/python tools/prepare_pdd.py --model pdd2
build/irodori-ane doctor --model pdd2
build/irodori-ane say --model pdd2 --seed 42 "おはようございます。今日はいい天気ですね。" -o pdd2.wav
build/irodori-ane bench --model pdd2 --runs 5
```

変換ツールはv5のQ8_0 GGUFとDeNAの配布ファイルのSHA-256を照合します。元の重みを残してダウンロードを再開できるようにするには、変換時に `--cache build/pdd-cache` を付けます。既存のv5ファイルを指定するときは `--base` を使います。`setup` は指定を省くとPDD2を準備します。`setup --all`、`bench --all`、`doctor --all` は従来どおり48 kHzのv5-mfとv5が対象です。

PDD2とPDD4は声の登録、`--voice-caption`、`--instructions`、タグに対応します。ステップ数はそれぞれ2と4に固定され、ガイダンスの強さは変更できません。`--cpu` で比較するときは、GGUFに含まれる従来の復号器を使うため48 kHzになります。

### PDD2で以前のFP16版から移行する

現在の `--model pdd2` はw384 W8A16を生成します。以前のFP16版だけを持っている場合は、次の手順でデコーダーを追加できます。v5-mf用に作成済みなら再利用できます。

```sh
.venv/bin/python tools/prepare_pdd.py --decoder w384 --weights int8 --output models
decoder=models/w384-24k-w8a16.ane
build/irodori-ane bench --model pdd2 --decoder "$decoder" --runs 7
build/irodori-ane voice --model pdd2 reference.wav speaker.voice.gguf
build/irodori-ane say --model pdd2 --decoder "$decoder" --voice speaker.voice.gguf \
  --seed 42 --text "おはようございます。今日はいい天気ですね。" -o pdd2-w8.wav
```

`--decoder` は `worker` でも使えます。PDD2にはw384を指定してください。省略すると `w384-24k-w8a16.ane` を使います。前のFP16版を使うには、`.venv/bin/python tools/prepare_pdd.py --decoder w384 --weights fp16 --output models` で準備し、`--model pdd2 --decoder models/w384-24k.ane` を指定してください。

## SwiftとiPhoneで使う

使うモデルの行にある3点を同じディレクトリに置きます。フォルダ内のファイル構成はそのままにしてください。

| モデル | GGUF | DiT | デコーダー |
|---|---|---|---|
| pdd2 | `pdd2.gguf` | `pdd2.ane` | `w384-24k-w8a16.ane` |
| pdd4 | `pdd4.gguf` | `pdd4.ane` | `w768-24k.ane` |

[Swiftの使用例](development.md#swift-から合成する)でファイル名を上表のGGUFとDiTに変更します。再生には `engine.sampleRate` を使ってください。PDDでは1秒あたり25フレームを生成し、1フレームを960サンプルに復号します。従来の48 kHzで再生すると速さも声の高さも変わります。先読みする場合は `maxBranches: 1` を指定します。

PDD2は `try IrodoriEngine(directoryURL: directory)` だけで初期化できます。FP16版を指定する場合は `init(modelURL:bundleURL:decoderURL:)` の `decoderURL` に `w384-24k.ane` を渡してください。

[実機での計測手順](device.md#実機で再現する)の `mf stream 5` を `pdd2 stream 5` または `pdd4 stream 5` に替えると、個別に測定できます。4モデルを続けて測るときは、各GGUFとPDDの4つのCore MLフォルダを `Documents/models` に置きます。配布版の `mf.ane`、`v5.ane`、`codec.ane` は `Documents/models/coreml-v4.2` に配置してください。起動引数を `suite` にすると、各モデルの結果を `Documents/suite-pdd2-stream.json` などに保存します。

登録した声で両版を測る場合は、w384のFP16版も準備し、[参照音声の準備と試聴ページの作り方](mf-w8.md#計測と試聴を再現する)に従って `s1` 〜 `s3` を登録します。標準文の時間を測る実録音は `s1` にします。`$out` は登録時と同じ出力先です。Macでは次のように各プロセスを起動します。

```sh
cmake --build build --target decoder-bench
for profile in pdd2 pdd2int; do
  build/decoder-bench "$profile" models/pdd2.gguf models/pdd2.ane models "$out/voices" "$out/mac"
done
```

iPhoneでは `Documents/models` にPDD2のGGUF、DiT、w384の両版を置き、`voice-bench pdd2` と `voice-bench pdd2int` で個別に起動します。MacとiPhoneのWAVをそろえて試聴ページを生成すると、最初にPDD2の両版が表示されます。

## 最適化と精度の確認

DiTは各ステップで1回だけ条件付き推論を行います。学習時と同じ余弦曲線に沿って時刻を選び、ステップごとに対応する32チャンネルの出力を使います。12層をまとめたCore MLグラフは重みをINT8、演算をFP16にし、1ブランチ用の入力形状を5種類用意しました。

復号器は32フレームずつ処理します。前後8フレームを重ね、境界の影響がある部分を捨てます。32フレーム未満のときだけ、余白が各層の出力に影響しないようマスクをかけます。32フレーム分がそろったときはマスクを省き、1回の推論で最初のPCMを返します。

Macで乱数入力を使って比較したところ、DiTの出力とQ8_0のCPU計算との信号対雑音比（SNR）はPDD2が27.1 dB、PDD4が25.7 dBでした。FP16版の復号器は1〜91フレームの7通りで、同じ重みを使ったPyTorchのFP32計算と比較しました。SNRは384チャンネル版で44.6〜46.6 dB、768チャンネル版で47.6〜49.2 dBでした。これらは数値の一致度を示す指標です。

```sh
.venv/bin/python tests/export_pdd.py
build/ane-check models/pdd2.gguf models/pdd2.ane
build/ane-check models/pdd4.gguf models/pdd4.ane
.venv/bin/python tests/pdd.py
swift test -c release -j 2
```

復号器をPyTorchと比較する場合だけ、PyTorchと変換前の重みも用意します。変換時に `--cache build/pdd-cache` を指定した場合は、次のように実行します。

```sh
.venv/bin/python tests/export_distilled.py build/pdd-cache/w384-24k models/w384-24k.ane
.venv/bin/python tests/export_distilled.py build/pdd-cache/w768-24k models/w768-24k.ane
```
