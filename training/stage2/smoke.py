from evaluate import *


def main():
    require(len({model_key(i) for i in range(1, 55)}) == 54, "task map")
    count = 0
    for i in range(1, 55):
        inputs(i, load=False)
        path = RUNS / model_key(i)
        if not path.exists():
            # Offline test only. Validate the metadata and CSVs without loading missing weights.
            continue
        count += 1
        net, m, df, old = inputs(i)
        _, d, f, s = task(i)
        rows = [0, len(df) // 2, len(df) - 1, int(np.where(df.y.values == 1)[0][0])]
        batch = torch.utils.data.Subset(Fields(d, f, s, m), rows)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.inference_mode():
            probs, meta = predict(net.to(device), batch, device, workers=0)
        print(d, meta, flush=True)
        print(
            replay(
                pd.DataFrame(probs, columns=VIEWS), {k: q[rows] for k, q in old.items()}
            )
        )
        if i in (1, 10) and (ROOT / "stage2_review").is_dir():
            local = ROOT / "stage2_review"
            prev = pd.read_csv(local / f"{d}_predictions.csv").merge(
                pd.read_csv(local / f"{d}_extra.csv"), on="file"
            )
            diff = abs(prev.iloc[rows][VIEWS].values - probs)
            print("26-view maximum error", diff.max())
            require(diff.max() < 0.005, "Pilot mismatch")
    require(count > 0, "No local weights")
    print("Checked 270 prediction files, loaded", count, "checkpoints")
    check_images()


if __name__ == "__main__":
    main()
