# gpu-bench

A single-file Python CLI for timing synthetic matrix products and image transforms across sizes. It records per-workload timings, throughput and peak CUDA tensor memory in JSON and turns saved runs into Markdown. Python's standard library is sufficient for CPU runs. PyTorch enables tensor execution and CUDA measurements.

AI-assisted development. MIT licensed.

## 使い方

Python 3.12 で動作確認。実行には `gpu_bench.py` だけを使います。入力はすべて合成データです。画像から3Dを生成するモデルの推論時間を予測するものではありません。

```sh
python3 gpu_bench.py probe
python3 gpu_bench.py bench
python3 gpu_bench.py report results.json
python3 -m unittest -v
```

- `probe` は JSON を標準出力に表示します。`-o probe.json` で保存できます。
- `bench` の既定出力は `results.json`、`report` は `benchmark.md` です。`-o` で変更できます。同名の出力は上書きします。
- `auto` では PyTorch から見える先頭の CUDA GPU、PyTorch CPU、標準 Python の順に選択します。`nvidia_smi` は検出した全GPUの一覧です。実行先は `environment.device` で確認してください。GPUが一覧にあっても PyTorch で利用できなければ CPU で計測します。

## GPUで解像度を比較する

Kaggle などの CUDA 対応 PyTorch 環境で、GPU での実行を必須にする例です。ノートブックの Python セルでは各コマンドの先頭に `!` を付けます。

```sh
python3 gpu_bench.py bench --device cuda --sizes 512 1024 2048 --channels 64 --repeats 5 -o scale.json
python3 gpu_bench.py report scale.json -o scale.md
```

`--device cuda` は CUDA が使えない場合に終了します。CPU に固定する場合は `--device cpu` を指定します。

| ケース | 入力と処理 | 既定の一辺 N | スループット |
|---|---|---|---|
| matmul | N×N の正方行列の積 | PyTorch 512, 1024, 2048 ／ 標準 Python 32, 64, 128 | 2N³ ÷ 秒 ÷ 10⁹ GFLOP/s |
| image | C×N×N の各値に x² + 0.1 を適用 | 512, 1024, 2048 | N² ÷ 秒 ÷ 10⁶ MPix/s |

行列は `--matrix-sizes`、画像は `--sizes` で一辺を複数指定できます。PyTorch は float32、標準 Python は行列に float、画像の格納に array('f') を使います。画像のチャネル数 C は CUDA で64、CPU で1です。MPix/s はチャネル数を掛けないため、比較時は C と実行環境をそろえてください。

### メモリ上限の読み方

C が一定なら、一辺が2倍になると入力の要素数は4倍になります。64チャネルの2048角では入力だけで1024 MiBです。演算中は中間結果や出力も領域を使います。余裕があれば `--sizes 512 1024 2048 3072 4096 5120` のように段階的に広げます。

- 各行の `peak_vram_mib` はケース開始前にピークをリセットした後の PyTorch CUDA テンソル割り当て最大値です。入力とウォームアップを含みます。予約キャッシュ、他プロセスを含むGPU全体の使用量とは異なります。CPU は JSON で null、表では — です。
- メモリ不足の例外は `status` が `oom` となり、次のケースに進みます。その行のピークは確保できた分だけです。昇順で最初の oom が今回の失敗点です。全行が ok なら上限は未観測です。OS によるプロセス強制終了は捕捉できません。特に CPU では過大なサイズを避けてください。
- 入力生成後に1回ウォームアップし、既定で3回計時します。CUDA はウォームアップ後と各演算後に同期します。`samples_ms` は各回の経過時間、`median_ms` は中央値です。スループットは中央値から計算します。OOM までに完了した標本は残し、失敗行の中央値とスループットは null にします。

## 既存ツールとの使い分け

- [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/) は GPU の状態確認に使えます。本ツールでも機種名と総メモリの取得に利用します。
- [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe) は演算ごとの時間やメモリの分析、[torch.utils.benchmark](https://docs.pytorch.org/docs/main/benchmark_utils.html) はコード片の反復計測に適しています。
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) は CPU と CUDA の処理を時系列で追う際に使えます。

gpu-bench は解像度を変えながら、ワークロード単位の時間とVRAMピーク、OOMの発生点を同じ形式のJSONとMarkdownで残すために作りました。
