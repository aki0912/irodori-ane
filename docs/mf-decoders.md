# v5-mf で DeNA の蒸留デコーダーを使う

v5-mf が生成した声の特徴を波形に戻す復号器を、3 種類から選べます。**合成時間を短くするなら w384、24 kHz で従来版に近い音を求めるなら w768** が候補です。指定を省くと従来の 48 kHz 版を使います。

w384 と w768 には FP16 版と W8A16 版があります。このページでは FP16 版を比較します。[W8A16 への変換方法と、登録した声での比較](mf-w8.md)もご覧ください。

## Mac と iPhone での速度

標準文「おはようございます。今日はいい天気ですね。」から 3.64 秒の音声を合成しました。w384 に替えると、全文の合成時間は Mac で 44.4%、iPhone で 42.6% 短くなりました。再生に使える最初の音声データが届くまでの短縮幅は、Mac で 8.5 ms、iPhone で 2.6 ms でした。

| モデルと復号器 | 出力 | Mac 合成完了 | 最初の音声 | iPhone 合成完了 | 最初の音声 |
|---|---:|---:|---:|---:|---:|
| v5-mf 従来版 | 48 kHz | 146.2 ms | 67.9 ms | 126.1 ms | 62.7 ms |
| v5-mf + w384 | 24 kHz | **81.3 ms** | **59.4 ms** | **72.4 ms** | **60.1 ms** |
| v5-mf + w768 | 24 kHz | 127.4 ms | 69.0 ms | 90.8 ms | 61.3 ms |
| PDD2 + w384 | 24 kHz | 66.7 ms | 44.7 ms | 56.2 ms | 44.0 ms |
| PDD4 + w768 | 24 kHz | 127.7 ms | 69.4 ms | 90.6 ms | 61.8 ms |
| v5 従来版 | 48 kHz | 594.0 ms | 515.6 ms | 504.0 ms | 441.5 ms |

違いが大きいのは全文の復号時間です。従来版、w384、w768 の順に、Mac では 91.6、27.0、73.1 ms、iPhone では 73.3、15.4、36.5 ms でした。v5-mf はどれも 4 ステップで音声の特徴を生成します。iPhone ではこの処理にどれも約 25 ms かかりました。再生開始を特に急ぐ場合は、生成も 2 ステップで済む PDD2 が最速です。

2026年12月17日に Apple M3 Pro（macOS 27.2.1、12 スレッド）と iPhone Duo 実機（iOS 27.3、6 スレッド）で、Release ビルドと Core ML を使って測りました。参照音声なし、seed 42 で各構成を 1 回予備合成し、続く 5 回の中央値を項目ごとに求めました。モデル読み込み、WAV 保存、再生機器の遅延は含みません。順番は v5-mf + w384、従来の v5-mf、v5-mf + w768、PDD2、PDD4、v5 です。iPhone の温度状態は全試行の前後で nominal でした。1 ms 程度の差から優劣は判断できません。

## 従来の v5-mf と音がどう変わるか

両端末で標準文、「ありがとう。」、「静かな図書室で、白いシャツの袖をそっと直した。」と[長文](pdd.md#macで短文と長文を読み上げた場合)を使いました。3 構成で音声の長さは文ごとに一致し、24 本の WAV に無音やクリッピングはありませんでした。標準文やサ行の多い文を聴いた範囲では、どれも言葉が明瞭で、間の取り方に大きな違いは感じませんでした。

| 端末 | 復号器 | 従来版との対数スペクトル相関 | 対数スペクトルの誤差（RMSE） | 実効音量の差 |
|---|---|---:|---:|---:|
| Mac | w384 | 0.920 | 6.36 dB | +0.19 dB |
| Mac | w768 | 0.941 | 5.50 dB | +0.08 dB |
| iPhone | w384 | 0.920 | 6.35 dB | +0.19 dB |
| iPhone | w768 | 0.941 | 5.47 dB | +0.08 dB |

表は各端末で従来版を基準にした 4 文の中央値です。48 kHz 音声を帯域制限して 24 kHz に変換し、音量差を測った後で実効値をそろえました。両端の 25 ms を除き、時間位置をずらさずに 100 Hz〜10 kHz の成分を比較しました。相関は 1 に近く、誤差は小さいほど従来版に似ています。

両端末の全 4 文で w768 のほうが従来版に近い結果でした。ただし、どちらの 24 kHz 版でも 12 kHz 以上の高域は再現できません。相関や誤差は自然さの点数ではありません。複数話者での評価や、複数人によるブラインド試聴は行っていません。PDD と v5 は音声の特徴を作るモデルも異なるため、この表から外しました。

## Mac で試す

[開発ガイド](development.md)に従ってビルドし、v5-mf を用意します。PDD 用に変換済みの復号器があれば、そのまま使えます。次の変換コマンドで復号器だけを用意することもできます。

```sh
build/irodori-ane setup --model v5-mf
.venv/bin/python tools/prepare_pdd.py --decoder w384 --output models
.venv/bin/python tools/prepare_pdd.py --decoder w768 --output models
build/irodori-ane bench --model v5-mf --runs 5
for width in 384 768; do
  decoder="models/w${width}-24k.ane"
  build/irodori-ane bench --model v5-mf --decoder "$decoder" --runs 5
  build/irodori-ane say --model v5-mf --decoder "$decoder" --seed 42 \
    --text "おはようございます。今日はいい天気ですね。" -o "mf-w${width}.wav"
done
```

`--decoder` は v5-mf の `say`、`worker`、`bench` で指定できます。試聴用の 4 文を保存し、標準文を比較するには次のコマンドを使います。

```sh
out=results/mf-decoders/mac
.venv/bin/python tests/mf_decoders.py --output "$out"
.venv/bin/python tests/mf_quality.py "$out/mf-stream.wav" "$out/mf-w384-stream.wav" "$out/mf-w768-stream.wav"
```

## Swift と iPhone で試す

`directory` をモデルの置き場所として、次のように指定します。再生には `engine.sampleRate` を使ってください。

```swift
let engine = try IrodoriEngine(
    modelURL: directory.appendingPathComponent("mf.gguf"),
    bundleURL: directory.appendingPathComponent("mf.ane"),
    decoderURL: directory.appendingPathComponent("w384-24k.ane")
)
```

[実機計測アプリ](device.md#実機で再現する)で単独計測する場合は、`Documents/models` に上記 3 点を置き、起動引数に `mf-w384 stream 5` または `mf-w768 stream 5` を指定します。後者では復号器を `w768-24k.ane` に替えます。

全 6 構成を測る起動引数は `mf-decoders` です。この一括計測では `Documents/models` に 4 種の GGUF、PDD の DiT と蒸留復号器を置き、`coreml-v4.2` サブフォルダに配布版の `mf.ane`、`v5.ane`、`codec.ane` を置きます。アプリは `Documents` に `decoders-` で始まる計測結果と WAV を保存します。
