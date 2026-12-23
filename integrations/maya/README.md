# AMBAC の動きチェック：Maya プラグイン（ベータ）

キーフレームで付けた動きを、フレームごとに調べます。もしそのフレームで「止まれ」と言われたら、それぞれの関節が止まれるかを判定します。
判定の基準は、関節の可動範囲とトルクの上限と、止め始めるまでの遅れです。

| 色 | 意味 |
| --- | --- |
| 緑 | モーター（筋肉）だけで範囲の中で止まれる |
| 黄 | 範囲の端のストッパー（靭帯）が受け止める |
| 橙 | 交換できる部品（逃がし）が滑って受け止める |
| 赤 | 硬い端に当たる（壊れる側） |

色は、指定した範囲の中で一番悪かった判定です。フレームごとの表は CSV に出せます。

> ベータ版の注意：関節を 1 つずつ見る判定（L1）だけです。関節どうしの振られ（肩を止めると肘が振られる）は見ていません。重力も入っていません。値は目安として使ってください。

## 動く環境

- Maya 2024 以降を想定しています（Python 3.10 以上）。Windows・macOS・Linux。
- 本物の Maya での確認はこれからです。Maya の代わりの部品を使った自動試験は、Python 3.10〜3.13 で通っています。
- numpy が要ります。Maya に入っていなければ、コマンドプロンプトで `mayapy -m pip install numpy` を実行します（`mayapy` は Maya の bin フォルダにあります）。

## 入れ方

初めての方は、キットの `START_HERE.txt`（10 分くらいの試し方）をどうぞ。

1. 配った zip（`ambac_maya_beta_*.zip`）を好きな場所に展開します（例：`C:\ambac`）。中は `install_ambac.py`、`plug-ins`、`scripts`、`examples`、`tools` です。フォルダの並びは変えないでください。
2. Maya を開き、`install_ambac.py` をビューポートにドラッグ＆ドロップします。
   - プラグインが読み込まれ、「自動で読み込む」に印が付きます（次に Maya を開いたときも入っています）。
   - メインメニューに **AMBAC** が出ます。
3. キットを別の場所に動かしたときは、もう一度 `install_ambac.py` をドラッグしてください。

ドラッグ＆ドロップが効かないときは、「Windows > Settings/Preferences > Plug-in Manager」の「Browse」で `plug-ins\ambac_check.py` を選び、「Auto load」に印を付けても同じです。

## まず見本で試す

新しいシーン（File > New Scene）で、メニューの **AMBAC > 見本で試す / Demo** を選びます（MEL なら `ambacCheck -demo;`）。
右腕の 3 つのジョイント（`R_shoulder`・`R_elbow`・`R_wrist`）ができ、肘が 0.25 秒で 0°→145° 曲がる動きを調べます。肘が黄色、肩と手首が緑になり、Script Editor に `R_elbow: ligament, -7.1 at 7` と出れば正しく動いています。

## 使い方

メニュー **AMBAC** から：

| 項目 | すること |
| --- | --- |
| 動きを調べる / Check | 再生範囲を調べて色を付ける（設定は前に選んだ JSON。まだなら付属の `examples/arm_config.json`） |
| 設定の JSON を選んで調べる… | 自分のリグ用の JSON を選んで調べる（選んだ JSON は覚えておきます） |
| タイムラインで色を追う / Live | 一度調べたあと、タイムスライダーを動かすと、そのフレームでの判定の色に変わる（範囲の外は端のフレームの色） |
| CSV に書き出す… | フレームごとの表を保存する |
| 色を消す | 付けた色を消す |
| ROS 2 の動きを読み込む… / Import robot motion… | ROS 2 で記録したロボットの動きを、キーフレームにして読み込む（下の「ROS 2 の動きを読み込む」） |
| 動作を確かめて結果を保存 / Self-test | 新しいシーンで見本と ROS 2 の動きの読み込みを試し、結果を `ambac_report_*.txt` に書く（保存していない変更があれば止まる） |
| キットのフォルダを開く | 設定の見本や手順書のある場所を開く |

Script Editor（MEL）で：

```mel
ambacCheck -demo;
ambacCheck -config "C:/ambac/examples/arm_config.json";
ambacCheck -config "C:/ambac/examples/arm_config.json" -start 1 -end 120 -csv "C:/ambac/result.csv";
ambacCheck -config "C:/ambac/examples/arm_config.json" -live;
ambacCheck -config "C:/ambac/examples/arm_config.json" -clear;
```

- `-config` を省くと付属の `examples/arm_config.json` を使います。
- `-start`・`-end`（長い名前は `-endFrame`）を省くと、タイムスライダーの再生範囲を使います。
- 結果の要約が Script Editor に出ます（関節ごとに、一番悪い判定、一番少ない余力［度］、そのフレーム）。
- `-live` は、調べた結果を覚えておき、タイムスライダーを動かすたびにそのフレームの色にします（ふつうは範囲の中で一番悪い色）。キーを直したら、もう一度 `-live`（メニューの Live）を選んでください。`-clear` で止まります。
- `-clear` で色を消します。

Python から使う場合：

```python
import maya.cmds as cmds
cmds.ambacCheck(config="C:/ambac/examples/arm_config.json", csv="C:/ambac/result.csv")
```

## ROS 2 の動きを読み込む

[simulation_AMBAC](https://github.com/okamasaya/simulation_AMBAC) の ROS 2 シミュレーターで動かしたロボットの動きを、Maya のキーフレームにします。

1. ROS 2 の側で記録します（手順は simulation_AMBAC の `docs/49_ros2_to_maya.md`）。JSON のファイルが 1 つできます。
2. Maya で **AMBAC > ROS 2 の動きを読み込む…** を選び、その JSON を選びます。
   見本は `examples/space_arm2_pitch90.json`（宇宙に浮いた、腕 2 本のロボットが、腕を回して体の向きを 90° 変える 14 秒）です。
3. 再生します。色は、3D の画面をクリックして `6` キーを押すと見えます。小さくて見えないときは `F` キーで寄ります。

```mel
ambacMotion -file "C:/ambac/yaw90.json";
ambacMotion -file "C:/ambac/yaw90.json" -start 101 -name "try2";
```

- 箱・球・円柱でできたロボットが、新しいグループ 1 つの下にできます。シーンにあるものは変えません。もう一度読み込むと、名前に番号の付いた別のグループが横に並びます。
- 消すときは、一番上のグループを消してください（色のマテリアルは残ります）。
- キーは、体の `translate`・`rotate` と、関節ごとの `rotate` 1 つに、1 コマずつ打ちます。どの関節がどのチャンネルかは、Script Editor に出ます。関節の軸の向きによって、ROS 2 の角度と符号が逆のことがあります。
- 1 秒のコマ数・長さの単位・上の向き（Y か Z）は、読み込んだときのシーンに合わせます。先に決めてから読み込んでください。後からコマ数を変えたときは、読み込み直すのが確実です。
- `-start` を省くと、再生範囲の始めから入ります。動きが入りきらないときは、再生範囲が広がります。

## 動作の確認（画面なし）

メニューの Self-test と同じ確認を、画面を開かずに行います。Maya の Python（`mayapy`）で、キットが自分の Maya で動くかを一度で確かめられます。コマンドプロンプトで：

```bat
"C:\Program Files\Autodesk\Maya2025\bin\mayapy.exe" C:\ambac\ambac_maya_beta_0.5\tools\smoke_test.py
```

（`Maya2025` は自分の版に、キットの場所は展開した場所に読み替えてください。）最後の行が `SMOKE TEST: PASS` なら大丈夫です。`FAIL` のときは、キットのフォルダにできた `ambac_report_*.txt` を送ってください（書けない場所なら、ホームフォルダにできます）。

## 設定（JSON）

```json
{
  "td_ms": 20,
  "joints": {
    "R_shoulder": {"attr": "rotateZ", "lo_deg": -60, "hi_deg": 170, "torque": 60, "inertia": 0.35},
    "R_elbow":    {"attr": "rotateY", "lo_deg": 0,   "hi_deg": 145, "torque": 40, "inertia": 0.07}
  }
}
```

| 項目 | 意味 | 単位 |
| --- | --- | --- |
| 関節名 | シーンのジョイントの名前（そのまま） | |
| `attr` | 見る回転のチャンネル（`rotateX`・`rotateY`・`rotateZ`） | |
| `lo_deg`・`hi_deg` | 可動範囲 | 度 |
| `torque` | 止めるのに使えるトルクの上限（向きで違えば `torque_pos`・`torque_neg`） | N·m |
| `inertia` | その関節が動かすものの慣性モーメント | kg·m² |
| `td_ms` | 止め始めるまでの遅れ（全部の関節で共通） | ms |
| `stroke_deg` | 範囲の端のストッパーの長さ（省くと 20） | 度 |
| `fuse` | true なら交換できる部品として扱う | |

`examples/arm_config.json` の値は、人の右腕のおおよその目安です。キャラクターやロボットに合わせて変えてください。

## 出力の CSV

1 行が「1 フレーム × 1 関節」です。列は `frame, t_s, joint, angle_deg, speed_deg_s, reserve_deg, layer` です。
`reserve_deg` は「範囲の端までの残り − 止めるのに要る角度」で、マイナスなら範囲の中では止まれません。

## ベータテスト

確認の順番と報告の書き方は [BETA_TEST.md](BETA_TEST.md) にあります。

## 困ったとき・感想

- `cannot import ambac_py`：zip のフォルダの並びが変わっていないか、numpy が入っているかを確かめてください。
- IK やコンストレイントで動かしているジョイントの値がおかしいとき：一度ベイク（Edit > Keys > Bake Simulation）してから試してください。値はフレームごとに `getAttr -time` で読んでいます。
- `... does not exist in the scene`：設定の関節名と `attr` が、シーンと合っているかを確かめてください。
- 感想や「この動きでこの判定はおかしい」という例は、シーンのフレーム範囲と CSV を添えて送ってもらえると助かります。
