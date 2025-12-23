import argparse, json
import numpy as np

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def cosine_matrix(A, B):
    # A: (m,d), B:(n,d)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ko_centroids", required=True)
    ap.add_argument("--ko_summary", required=True)
    ap.add_argument("--en_centroids", required=True)
    ap.add_argument("--en_summary", required=True)
    ap.add_argument("--topn", type=int, default=3)
    args = ap.parse_args()

    koC = np.load(args.ko_centroids).astype(np.float32)
    enC = np.load(args.en_centroids).astype(np.float32)
    koS = load_json(args.ko_summary)
    enS = load_json(args.en_summary)

    M = cosine_matrix(koC, enC)
    print(f"Cosine matrix shape: {M.shape}  (ko_clusters x en_clusters)\n")

    for i in range(M.shape[0]):
        sims = M[i]
        order = np.argsort(-sims)[:args.topn]
        print(f"KO cluster {i} | rep: {koS[i]['rep_sentence']}")
        for rank, j in enumerate(order, start=1):
            print(f"  top{rank}: EN cluster {j}  cos={sims[j]:.4f}")
            print(f"        EN rep: {enS[j]['rep_sentence']}")
        print()

if __name__ == "__main__":
    main()
