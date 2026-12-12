# iPhone Duo での音声合成

## 初版と復号器の最適化後を比較する

2026年12月13日、iPhone Duo（iPhone19,4、iOS 27.2.1）で「おはようございます。今日はいい天気ですね。」を合成しました。初版 `98eb3e7` と最適化後 `19ba2e1` はともに ANE 併用です。各モデルとも出力は48 kHz、174,720サンプル（3.64秒）でした。

| モデル | 初版の中央値（最小〜最大） | 最適化後の中央値（最小〜最大） | 速度比 | 初版に対する波形 SNR |
|---|---:|---:|---:|---:|
| v5-mf、4ステップ | 0.753秒（0.720〜0.765） | 0.331秒（0.311〜0.378） | 2.27倍 | 45.08 dB |
| v5、40ステップ | 2.467秒（2.449〜2.515） | 1.821秒（1.793〜1.865） | 1.35倍 | 46.63 dB |

Release、Q8_0、参照音声なし、seed 42、独自スレッドプールは2スレッドです。同じプロセスで両版を各1回ウォームアップし、初版、最適化後の順で交互に各5回測りました。モデルの読み込み、計画取得、WAV 保存と検査は除きました。全20回でエラー、無音、非有限値、クリッピングはありません。温度状態は v5-mf が全回 nominal、v5 が全回 fair でした。別の5回ずつの測定では速度比は2.18倍と1.29倍で、最適化後の WAV は本測定とバイト単位で一致しました。初回起動の待ち時間、消費電力、Mac の速度は評価していません。

| モデル | サンプリングの中央値 | 波形復号の中央値 | Core ML 予測回数 | 最適化後の RTF |
|---|---:|---:|---:|---:|
| v5-mf | 0.158 → 0.129秒 | 0.527 → 0.152秒 | 96 → 147 | 0.091 |
| v5 | 1.826 → 1.615秒 | 0.593 → 0.157秒 | 960 → 1,011 | 0.500 |

両モデルで最も大きく短縮したのは波形復号です。v5 では今も40ステップのサンプリングが合成時間の約89%を占めます。`MLComputePlan` で ANE が優先された `conv` は全73件でした。転置畳み込みはこの集計に含めていません。実行時のデバイス割り当ては直接測定していません。

### 波形を保つために残した計算

- 復号器の4段すべてを FP16 にした試作では、v5-mf の波形 SNR は28.9 dBでした。第3段の8倍アップサンプリングだけを CPU の単精度計算に戻し、続く残差処理を Core ML に渡しています。
- 入力を分割するときは、隣の区間に依存する端の出力を捨て、末尾の窓を実データの末尾に合わせます。窓より短い段は CPU で計算します。CPU 側では Snake の正弦計算をまとめ、attention のヘッドとゲートを並列化しました。
- 比較は16ビット WAV への変換前の Float32 波形で行い、初版と同じサンプル数かつ SNR 30 dB 以上を採用の目安にしました。追加で「ありがとう。」（1.16秒）と「電車が到着するまで、あと少し時間があります。窓の外には、雪をかぶった山が見えました。」（9.24秒）を各1回比較し、両モデルで48.5 dB以上でした。3種類の入力で生成した音声を試聴しました。波形の一致度だけで自然さを判定することはできません。多様な話者を使った主観評価は行っていません。

ローカルの `results/optimization/final` に `mf-old.wav`、`mf-new.wav`、`v5-old.wav`、`v5-new.wav` と比較結果の JSON があります。追加の音声は `results/optimization/short` と `results/optimization/longer` にあります。音声、モデル、実測の生データは Git 管理外です。

## 初版での CPU と ANE 併用の比較

2026年12月13日、実機の iPhone Duo（iPhone19,4、iOS 27.2.1）で「おはようございます。今日はいい天気ですね。」を合成しました。どちらのモデルも 48 kHz で 174,720 サンプル、3.64 秒の音声を出力しました。

| モデル | CPU の中央値（最小〜最大） | ANE 併用の中央値（最小〜最大） | ANE 併用の RTF |
|---|---:|---:|---:|
| v5-mf、4ステップ | 0.840 秒（0.752〜0.930） | 0.676 秒（0.666〜0.682） | 0.186 |
| v5、40ステップ | 4.541 秒（4.509〜4.584） | 2.311 秒（2.285〜2.476） | 0.635 |

RTF は合成時間を出力音声の長さで割った値です。比較対象はこのプロジェクトの Accelerate 版です。Linux 版 irodori-cpu との比較は行っていません。

v5 は同じ時間で合成できる音声の長さが約 1.97 倍になりました。サンプリングの中央値が 3.911 秒から 1.765 秒に短縮し、全体の短縮分の大半を占めました。v5-mf はサンプリングが 0.273 秒から 0.165 秒に短縮しましたが、ANE 併用時も波形の復号に 0.468 秒かかりました。合成全体の中央値の差は 0.164 秒で、CPU 側の測定幅 0.178 秒を下回りました。事前に決めた基準では v5-mf の合成全体の高速化は判定保留です。

### 初版の条件と確認範囲

- Release ビルドで、両方のエンジンを同一プロセスに読み込みました。Q8_0、参照音声なし、seed 42、独自のスレッドプールは2スレッドです。Accelerate 内部のスレッド数は OS に委ねています。
- 各エンジンを1回ずつウォームアップし、CPU、ANE 併用の順で交互に各5回合成しました。計測対象は `synthesize` の呼び出しです。モデルのロード、実行計画の取得、出力検査、WAV の書き込みは除外しました。測定前後の温度状態は全回 nominal でした。
- 全20回で無音、非有限値、クリッピング、WAV の読み戻しエラーはありませんでした。両モデルの ANE 併用版を試聴し、入力文を確認しました。CPU 版に対する波形 SNR は v5-mf が 15.51 dB、v5 が 9.67 dB です。波形は一致しません。多様な話者や長文での品質、消費電力、他機種の性能は未評価です。
- [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan) では、各モデルの変換対象の畳み込み48件すべてで ANE が優先されました。予測回数は実際に Core ML が結果を返した回数です。実行中の ANE 占有率や CPU への切り替えは直接計測していません。

### 初版の演算の分担

`src/dit.cpp` は各ブロックで Q、K、V、ゲートの射影をまとめ、別のグラフで SwiGLU と出力射影を実行します。`tools/export.py` はこれらの行列積を FP16 の 1×1 畳み込みに変換します。行ごとに独立した計算なので、最後のタイルだけ空きをゼロで埋めて、実際の行数に戻せます。テキスト処理、可変長の attention、ガイダンス、音声の復号には CPU を使います。

最初の64行版では Core ML の予測が v5-mf で192回、v5 で2,400回ありました。NEON で配列の転置をまとめ、v5-mf を128行、ガイダンスで行数が増える v5 を192行にしたところ、予測回数は96回と960回になりました。両モデルで変更前後の ANE 併用版の WAV がバイト単位で一致しました。タイル幅と転置を同時に変えたため、それぞれ単独の効果は分かりません。

実測データは `results/mf.json` と `results/v5.json`、試聴用の WAV は `results/mf-ane.wav` と `results/v5-ane.wav` です。64行版は `results/64` にあります。各 JSON の `load_seconds` には両エンジンの初期化と計画取得が含まれます。

## 実機で再現する

初版との比較には Git 履歴に `98eb3e7` が必要です。ビルド時にこのコミットからソースを取り出します。現行版の CPU と ANE 併用だけを比べる場合は下の設定を `-DIRODORI_REFERENCE=OFF` にします。

[モデルの準備](../README.md) を済ませます。開発者モードを有効にしたペアリング済みの実機を使います。`DEVICE` には `xcrun devicectl list devices` の実機識別子を設定します。`PROFILE` は端末と `org.irodori.ane.bench` が対象の開発用プロファイル、`IDENTITY` は対応する Apple Development 署名 ID です。署名スクリプトにはこの2つの環境変数を渡します。

```sh
cmake -S . -B build-ios -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 -DCMAKE_BUILD_TYPE=Release -DIRODORI_REFERENCE=ON
cmake --build build-ios -j 2
ios/sign.sh
app=org.irodori.ane.bench
xcrun devicectl device install app --device "$DEVICE" build-ios/IrodoriBench.app
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$app" --source models --destination Documents/models
```

転送前に `models` に対象モデル以外のファイルがないことを確認します。アプリは結果を同名で上書きします。過去の結果が必要な場合は先に保存してください。

```sh
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing \
  --console "$app" mf compare 5
```

画面に完了が表示されたら Ctrl+C で終了し、`mf` を `v5` に替えてもう一度実行します。アプリを手動で開くと、既定で v5-mf の ANE 併用版だけを実行します。

```sh
mkdir -p results/recheck
for file in mf-compare.json v5-compare.json mf-old.wav mf-new.wav v5-old.wav v5-new.wav; do
  xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$app" --source "Documents/$file" --destination "results/recheck/$file"
done
python3 tests/device_results.py results/recheck
```

`compare` の代わりに `both` を指定すると現行版の CPU と ANE 併用を測れます。転送するファイルは `mf.json`、`v5.json`、`mf-ane.wav`、`mf-cpu.wav`、`v5-ane.wav`、`v5-cpu.wav` です。比較モードごとに別の出力先を使います。入力を変更するときは回数の後に引用符で囲んだ文章を渡します。
