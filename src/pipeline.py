"""Pipeline klasifikasi deteksi website phishing (adaptasi 7 tahap regresi3.py)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABEL_MAP = {-1: "Phishing", 1: "Legitimate"}
CLASS_LABELS = [-1, 1]
TARGET_NAMES = ["Phishing (-1)", "Legitimate (1)"]


def load_and_split(csv_path="dataset/phishing.csv", test_size=0.2, random_state=42):
    """Muat CSV (read-only), buang kolom Index, lalu split 80/20 terstratifikasi."""
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ("Index", "class")]
    X = df[feature_cols].copy()
    y = df["class"].copy()

    n_rows = len(df)
    n_unique_patterns = int(X.drop_duplicates().shape[0])
    n_duplicate_patterns = n_rows - n_unique_patterns
    class_counts = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    summary = {
        "n_rows": n_rows,
        "n_features": len(feature_cols),
        "missing_values": int(df.isna().sum().sum()),
        "class_counts": class_counts,
        "n_unique_patterns": n_unique_patterns,
        "n_duplicate_patterns": n_duplicate_patterns,
        "duplicate_rate": n_duplicate_patterns / n_rows,
    }
    return {
        "df": df,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "summary": summary,
    }


def build_models(random_state=42):
    """Bangun baseline DummyClassifier, RandomForestClassifier, dan Pipeline(StandardScaler, SVC)."""
    return {
        "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state, n_jobs=-1
        ),
        "SVM (SVC)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", random_state=random_state)),
            ]
        ),
    }


def evaluate_models(X_train, X_test, y_train, y_test, random_state=42):
    """Latih semua model, hitung metrik uji, 5-fold CV (overfit gap), dan cek pola unseen."""
    models = build_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Identifikasi baris X_test yang kombinasi 30 fiturnya belum pernah muncul di X_train
    train_patterns = set(map(tuple, X_train.to_numpy()))
    unseen_mask = np.array([tuple(r) not in train_patterns for r in X_test.to_numpy()])
    unseen_count = int(unseen_mask.sum())
    seen_count = int((~unseen_mask).sum())

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        cv_res = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            return_train_score=True,
        )
        train_acc_mean = float(cv_res["train_accuracy"].mean())
        cv_acc_mean = float(cv_res["test_accuracy"].mean())

        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision_phishing": float(
                precision_score(y_test, y_pred, pos_label=-1, zero_division=0)
            ),
            "recall_phishing": float(
                recall_score(y_test, y_pred, pos_label=-1, zero_division=0)
            ),
            "f1_phishing": float(
                f1_score(y_test, y_pred, pos_label=-1, zero_division=0)
            ),
            "report": classification_report(
                y_test,
                y_pred,
                labels=CLASS_LABELS,
                target_names=TARGET_NAMES,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=CLASS_LABELS),
            "cv_acc_mean": cv_acc_mean,
            "cv_acc_std": float(cv_res["test_accuracy"].std()),
            "cv_f1_mean": float(cv_res["test_f1_macro"].mean()),
            "train_acc_mean": train_acc_mean,
            "overfit_gap": train_acc_mean - cv_acc_mean,
            "unseen_accuracy": float(
                accuracy_score(y_test.iloc[unseen_mask], y_pred[unseen_mask])
            )
            if unseen_count > 0
            else float("nan"),
            "seen_accuracy": float(
                accuracy_score(y_test.iloc[~unseen_mask], y_pred[~unseen_mask])
            )
            if seen_count > 0
            else float("nan"),
        }

    candidates = ["Random Forest", "SVM (SVC)"]
    best_model_name = max(
        candidates,
        key=lambda n: (metrics[n]["accuracy"], metrics[n]["f1_phishing"]),
    )

    return {
        "models": models,
        "metrics": metrics,
        "best_model_name": best_model_name,
        "unseen_stats": {
            "total_test": len(X_test),
            "unseen_count": unseen_count,
            "seen_count": seen_count,
            "unseen_rate": unseen_count / len(X_test),
        },
    }


def predict_new_samples(model, feature_cols):
    """Uji prediksi pada 3 profil website baru (aman, phishing tipikal, borderline)."""
    safe_row = {col: 1 for col in feature_cols}
    safe_row["WebsiteForwarding"] = 0

    phishing_row = {col: -1 for col in feature_cols}
    phishing_row["WebsiteForwarding"] = 1

    borderline_row = {col: 1 for col in feature_cols}
    for col in [
        "LongURL",
        "SubDomains",
        "HTTPS",
        "AnchorURL",
        "LinksInScriptTags",
        "ServerFormHandler",
        "WebsiteTraffic",
        "LinksPointingToPage",
    ]:
        if col in borderline_row:
            borderline_row[col] = 0
    for col in ["PrefixSuffix-", "DomainRegLen", "AgeofDomain", "PageRank"]:
        if col in borderline_row:
            borderline_row[col] = -1
    borderline_row["WebsiteForwarding"] = 1

    profiles = [
        "Website Aman (HTTPS valid, domain tua, trafik tinggi)",
        "Website Phishing Tipikal (IP di URL, tanpa HTTPS, domain baru, anchor mencurigakan)",
        "Website Borderline (HTTPS meragukan, subdomain berlebih, trafik sedang)",
    ]
    X_new = pd.DataFrame([safe_row, phishing_row, borderline_row])[list(feature_cols)]
    preds = model.predict(X_new)

    return pd.DataFrame(
        {
            "Profil": profiles,
            "Prediksi_Kode": [int(p) for p in preds],
            "Prediksi_Label": [LABEL_MAP[int(p)] for p in preds],
        }
    )


def save_plots(results, output_dir="output", show=False):
    """Simpan visualisasi Confusion Matrix model terbaik dan grafik perbandingan akurasi."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    best_name = results["best_model_name"]
    best_m = results["metrics"][best_name]
    cm = best_m["confusion_matrix"]
    cm_pct = cm / cm.sum() * 100.0
    annot = np.array(
        [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
    )

    fig1, ax1 = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        ax=ax1,
    )
    ax1.set_title(
        f"Confusion Matrix — {best_name}\n(Test Accuracy: {best_m['accuracy']:.2%})"
    )
    ax1.set_xlabel("Prediksi Model")
    ax1.set_ylabel("Label Aktual")
    fig1.tight_layout()
    cm_file = out_path / "confusion_matrix_best.png"
    fig1.savefig(cm_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig1)

    model_names = ["Random Forest", "SVM (SVC)"]
    full_accs = [results["metrics"][m]["accuracy"] * 100 for m in model_names]
    unseen_accs = [results["metrics"][m]["unseen_accuracy"] * 100 for m in model_names]
    dummy_acc = results["metrics"]["Baseline (Dummy)"]["accuracy"] * 100

    x = np.arange(len(model_names))
    width = 0.34
    fig2, ax2 = plt.subplots(figsize=(7.5, 5.0))
    bars_full = ax2.bar(
        x - width / 2, full_accs, width, label="Full Test Set", color="#2563eb"
    )
    bars_unseen = ax2.bar(
        x + width / 2, unseen_accs, width, label="Unseen Patterns Only", color="#f59e0b"
    )
    ax2.axhline(
        dummy_acc,
        color="#6b7280",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline Dummy ({dummy_acc:.2f}%)",
    )

    for bar in list(bars_full) + list(bars_unseen):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax2.set_ylim(0, 108)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names)
    ax2.set_ylabel("Akurasi (%)")
    ax2.set_title("Perbandingan Akurasi: Random Forest vs SVM (SVC)")
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    cmp_file = out_path / "model_comparison.png"
    fig2.savefig(cmp_file, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return {
        "confusion_matrix_best": str(cm_file),
        "model_comparison": str(cmp_file),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data = load_and_split(root / "dataset" / "phishing.csv")
    s = data["summary"]
    print("=== 1. RINGKASAN DATASET ===")
    print(
        f"Baris: {s['n_rows']}, Fitur: {s['n_features']}, Missing: {s['missing_values']}"
    )
    print(f"Distribusi Kelas: {s['class_counts']}")
    print(
        f"Pola Fitur Unik: {s['n_unique_patterns']} | Duplikat: {s['n_duplicate_patterns']} ({s['duplicate_rate']:.1%})"
    )

    res = evaluate_models(
        data["X_train"], data["X_test"], data["y_train"], data["y_test"]
    )
    u = res["unseen_stats"]
    print(f"\n=== 2. DIAGNOSTIK KEJENUHAN TEST SET ({u['total_test']} baris) ===")
    print(
        f"Seen di Train: {u['seen_count']} | Unseen Patterns: {u['unseen_count']} ({u['unseen_rate']:.1%})"
    )

    print("\n=== 3. HASIL EVALUASI MODEL ===")
    for name, m in res["metrics"].items():
        print(f"\n--- {name} ---")
        print(
            f"Test Acc: {m['accuracy']:.4f} | Seen Acc: {m['seen_accuracy']:.4f} | Unseen Acc: {m['unseen_accuracy']:.4f}"
        )
        print(
            f"5-Fold CV Acc: {m['cv_acc_mean']:.4f} ± {m['cv_acc_std']:.4f} | Train Acc: {m['train_acc_mean']:.4f} | Overfit Gap: {m['overfit_gap']:.4f}"
        )
        print(f"CV F1-Macro: {m['cv_f1_mean']:.4f}")
        print(m["report"])
        print("Confusion Matrix [rows=aktual(-1,1), cols=pred(-1,1)]:")
        print(m["confusion_matrix"])

    best_name = res["best_model_name"]
    print(f"\nModel Terbaik: {best_name}")

    preds = predict_new_samples(res["models"][best_name], data["X"].columns)
    print("\n=== 4. PREDIKSI 3 SAMPEL DATA BARU ===")
    print(preds.to_string(index=False))

    saved = save_plots(res, output_dir=root / "output", show=False)
    print("\n=== 5. VISUALISASI TERSIMPAN ===")
    print(saved)

    # Self-checks sesuai PRD
    assert "Index" not in data["X"].columns and data["X"].shape[1] == 30
    assert abs(len(data["X_test"]) / len(data["X"]) - 0.2) < 0.005
    dummy_acc = res["metrics"]["Baseline (Dummy)"]["accuracy"]
    for model_name in ["Random Forest", "SVM (SVC)"]:
        acc = res["metrics"][model_name]["accuracy"]
        assert 0.70 < acc < 1.00, f"Akurasi anomali pada {model_name}: {acc}"
        assert acc > dummy_acc, f"{model_name} tidak mengalahkan baseline dummy"
    for p in saved.values():
        path = Path(p)
        assert path.exists() and path.stat().st_size > 0, f"Plot hilang/kosong: {p}"
    assert len(preds) == 3 and set(preds["Prediksi_Kode"]).issubset({-1, 1})
    print("\nALL SELF-CHECKS PASSED")
