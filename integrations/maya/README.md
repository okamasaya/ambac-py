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

- Maya 2024 以降を想定しています（Python 3.11 以上）。Windows・macOS・Linux。
- numpy が要ります。Maya に入っていなければ、コマンドプロンプトで `mayapy -m pip install numpy` を実行します（`mayapy` は Maya の bin フォルダにあります）。

## 入れ方

1. 配布した zip（`ambac_maya_beta_*.zip`）を好きな場所に展開します（例：`C:\ambac`）。中は `plug-ins`、`scripts`、`examples` の 3 つです。フォルダの並びは変えないでください。
2. Maya で「Windows > Settings/Preferences > Plug-in Manager」を開き、「Browse」で `plug-ins\ambac_check.py` を選びます。
3. 自分のリグに合わせて `examples\arm_config.json` を書き換えます（下の「設定」）。

## 使い方

Script Editor（MEL）で：

```mel
ambacCheck -config "C:/ambac/examples/arm_config.json";
ambacCheck -config "C:/ambac/examples/arm_config.json" -start 1 -end 120 -csv "C:/ambac/result.csv";
ambacCheck -config "C:/ambac/examples/arm_config.json" -clear;
```

- `-start`・`-end` を省くと、タイムスライダーの再生範囲を使います。
- 結果の要約が Script Editor に出ます（関節ごとに、一番悪い判定、一番少ない余力［度］、そのフレーム）。
- `-clear` で色を消します。

Python から使う場合：

```python
import maya.cmds as cmds
cmds.ambacCheck(config="C:/ambac/examples/arm_config.json", csv="C:/ambac/result.csv")
```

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
