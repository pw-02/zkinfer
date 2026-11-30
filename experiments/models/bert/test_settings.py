import ezkl

model = "experiments/models/bert/bert_tiny_zk.onnx"

for scale in [12, 10, 8, 6, 4, 2, 0]:
    args = ezkl.PyRunArgs()
    args.input_visibility = "public"
    args.output_visibility = "public"
    args.param_visibility = "fixed"
    # args.input_scale = scale
    # args.param_scale = scale

    try:
        ezkl.gen_settings(
            model,
            f"experiments/models/bert/bert_settings_{scale}.json",
            py_run_args=args,
        )
        print(f"Scale {scale}: SUCCESS")
    except Exception as exc:
        print(f"Scale {scale}: FAILED — {exc}")