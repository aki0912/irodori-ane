# PDDで日本語を24 kHzの音声にする

0.5.0では、DeNAの[2ステップ版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)と[4ステップ版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step)を使えます。どちらも[蒸留デコーダー](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder)で音声を復号します。使用した重みの配布元とライセンスは[モデルの出典](../licenses/DeNA.md)をご覧ください。

| 選び方 | モデル | デコーダー | 出力 |
|---|---|---|---|
| 待ち時間を短くする | `pdd2` | w384-24k | 24 kHz |
| 4ステップで生成し、大きいデコーダーを使う | `pdd4` | w768-24k | 24 kHz |
| 48 kHzの出力を使う | `v5-mf`（標準）、`v5` | 従来の共通デコーダー | 48 kHz |

## 3.64秒の音声を作るのにかかった時間

2026年12月17日、同じ端末で測り直したところ、**PDD2の合成速度はv5-mfの約2.21倍（Mac）、約2.12倍（iPhone）** でした。下表の「最初のPCM」は、合成開始から再生用の最初の音声データを受け取るまでの時間です。RTFxは1秒で生成できる音声の秒数です。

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

## 原版の irodori-cpu と比較する

[Macの比較表](../README.md#mac-での合成時間)では、原版の `irodori-cpu` と、このプロジェクトでApple向けに高速化した `--cpu` を別々に掲載しています。原版が対応するのは `v5-mf` と `v5` です。PDDを `--cpu` で実行すると、従来の48 kHz復号器を使います。次の表では、同じ24 kHzの復号器を使うPyTorch版とCore ML版を比較します。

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

変換ツールはv5のQ8_0 GGUFとDeNAの配布ファイルのSHA-256を照合します。元の重みを残してダウンロードを再開できるようにするには、変換時に `--cache build/pdd-cache` を付けます。既存のv5ファイルを指定するときは `--base` を使います。PDDはローカルで変換するため、`setup` と `bench --all`、`doctor --all` の対象は従来どおりv5-mfとv5です。

PDD2とPDD4は声の登録、`--voice-caption`、`--instructions`、タグに対応します。ステップ数はそれぞれ2と4に固定され、ガイダンスの強さは変更できません。`--cpu` で比較するときは、GGUFに含まれる従来の復号器を使うため48 kHzになります。

## SwiftとiPhoneで使う

使うモデルの行にある3点を同じディレクトリに置きます。フォルダ内のファイル構成はそのままにしてください。

| モデル | GGUF | DiT | デコーダー |
|---|---|---|---|
| pdd2 | `pdd2.gguf` | `pdd2.ane` | `w384-24k.ane` |
| pdd4 | `pdd4.gguf` | `pdd4.ane` | `w768-24k.ane` |

[Swiftの使用例](development.md#swift-から合成する)でファイル名を上表のGGUFとDiTに変更します。再生には `engine.sampleRate` を使ってください。PDDでは1秒あたり25フレームを生成し、1フレームを960サンプルに復号します。従来の48 kHzで再生すると速さも声の高さも変わります。先読みする場合は `maxBranches: 1` を指定します。

[実機での計測手順](device.md#実機で再現する)の `mf stream 5` を `pdd2 stream 5` または `pdd4 stream 5` に替えると、個別に測定できます。4モデルを続けて測るときは、各GGUFとPDDの4つのCore MLフォルダを `Documents/models` に置きます。配布版の `mf.ane`、`v5.ane`、`codec.ane` は `Documents/models/coreml-v4.2` に配置してください。起動引数を `suite` にすると、各モデルの結果を `Documents/suite-pdd2-stream.json` などに保存します。

## 最適化と精度の確認

DiTは各ステップで1回だけ条件付き推論を行います。学習時と同じ余弦曲線に沿って時刻を選び、ステップごとに対応する32チャンネルの出力を使います。12層をまとめたCore MLグラフは重みをINT8、演算をFP16にし、1ブランチ用の入力形状を5種類用意しました。

復号器はFP16で32フレームずつ処理します。前後8フレームを重ね、境界の影響がある部分を捨てます。32フレーム未満のときだけ、余白が各層の出力に影響しないようマスクをかけます。32フレーム分がそろったときはマスクを省き、1回の推論で最初のPCMを返します。

Macで乱数入力を使って比較したところ、DiTの出力とQ8_0のCPU計算との信号対雑音比（SNR）はPDD2が27.1 dB、PDD4が25.7 dBでした。復号器は1〜91フレームの7通りで、同じ重みを使ったPyTorchのFP32計算と比較しました。SNRは384チャンネル版で44.6〜46.6 dB、768チャンネル版で47.6〜49.2 dBでした。これらは数値の一致度を示す指標です。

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
