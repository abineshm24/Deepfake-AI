import { useState, useRef, useCallback } from "react";
import { analyzeFile, analyzeUrl } from "../api/analyze";

const ANALYSIS_STEPS = [
    "📥 Input Processing",
    "🎞️ Frame Extraction",
    "👤 Face Detection (MTCNN)",
    "✂️ Face Cropping",
    "📐 Face Alignment",
    "📏 Image Resizing",
    "🔄 Data Augmentation (TTA)",
    "⚖️ Normalization",
    "🧠 Deep Learning Inference (ViT + Xception + EfficientNet)",
    "📊 Output — Real / Deepfake Prediction",
];

function getScoreColor(score) {
    if (score >= 70) return "var(--danger)";
    if (score >= 50) return "#ff5252";
    if (score >= 30) return "#66bb6a";
    return "var(--success)";
}

function getVerdictClass(score) {
    if (score >= 50) return "verdict-fake";
    return "verdict-authentic";
}

function getMethodBadgeStyle(score) {
    if (score >= 60) return { background: "var(--danger-soft)", color: "var(--danger)" };
    if (score >= 35) return { background: "var(--warning-soft)", color: "var(--warning)" };
    return { background: "var(--success-soft)", color: "var(--success)" };
}

export default function DashboardPage() {
    const [state, setState] = useState("idle"); // idle | analyzing | results
    const [result, setResult] = useState(null);
    const [error, setError] = useState("");
    const [url, setUrl] = useState("");
    const [dragOver, setDragOver] = useState(false);
    const [progressStep, setProgressStep] = useState(0);
    const fileRef = useRef(null);

    const simulateProgress = useCallback(() => {
        let step = 0;
        const interval = setInterval(() => {
            step++;
            setProgressStep(step);
            if (step >= ANALYSIS_STEPS.length) clearInterval(interval);
        }, 500);
        return interval;
    }, []);

    const handleAnalyze = useCallback(
        async (source) => {
            setState("analyzing");
            setError("");
            setResult(null);
            setProgressStep(0);

            const progressInterval = simulateProgress();

            try {
                let res;
                if (source instanceof File) {
                    res = await analyzeFile(source);
                } else {
                    res = await analyzeUrl(source);
                }
                setResult(res);
                setState("results");
            } catch (err) {
                setError(err.message || "Analysis failed. Make sure the backend is running.");
                setState("idle");
            } finally {
                clearInterval(progressInterval);
                setProgressStep(ANALYSIS_STEPS.length);
            }
        },
        [simulateProgress]
    );

    const handleDrop = useCallback(
        (e) => {
            e.preventDefault();
            setDragOver(false);
            const file = e.dataTransfer.files[0];
            if (file) handleAnalyze(file);
        },
        [handleAnalyze]
    );

    const handleFileSelect = useCallback(
        (e) => {
            const file = e.target.files[0];
            if (file) handleAnalyze(file);
        },
        [handleAnalyze]
    );

    const handleUrlSubmit = useCallback(
        (e) => {
            e.preventDefault();
            if (url.trim()) handleAnalyze(url.trim());
        },
        [url, handleAnalyze]
    );

    const resetState = () => {
        setState("idle");
        setResult(null);
        setError("");
        setUrl("");
        setProgressStep(0);
    };

    return (
        <div className="dashboard-page">
            <div className="container">
                <div className="dashboard-header">
                    <h1>🔍 DeepFake Analyzer</h1>
                    <p>Upload media or paste a URL to detect AI-generated content</p>
                </div>

                {error && (
                    <div className="auth-error" style={{ maxWidth: 700, margin: "0 auto 24px" }}>
                        {error}
                    </div>
                )}

                {/* IDLE: Upload Zone */}
                {state === "idle" && (
                    <div className="upload-section animate-fade-in">
                        <div
                            className={`upload-zone ${dragOver ? "drag-over" : ""}`}
                            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                            onDragLeave={() => setDragOver(false)}
                            onDrop={handleDrop}
                            onClick={() => fileRef.current?.click()}
                        >
                            <span className="upload-icon">📁</span>
                            <h3 className="upload-title">
                                Drag & Drop your file here
                            </h3>
                            <p className="upload-subtitle">or click to browse your computer</p>
                            <div className="upload-formats">
                                {["JPG", "PNG", "WebP", "MP4", "WebM", "MOV"].map((f) => (
                                    <span className="format-tag" key={f}>{f}</span>
                                ))}
                            </div>
                            <input
                                ref={fileRef}
                                type="file"
                                accept="image/*,video/*"
                                onChange={handleFileSelect}
                                style={{ display: "none" }}
                            />
                        </div>

                        <div className="divider-or">OR</div>

                        <form onSubmit={handleUrlSubmit} className="url-input-group">
                            <input
                                className="form-input"
                                type="url"
                                placeholder="Paste YouTube Shorts, Instagram Reel, or any media URL..."
                                value={url}
                                onChange={(e) => setUrl(e.target.value)}
                            />
                            <button type="submit" className="btn btn-primary" disabled={!url.trim()}>
                                Analyze URL
                            </button>
                        </form>
                    </div>
                )}

                {/* ANALYZING: Progress */}
                {state === "analyzing" && (
                    <div className="glass-card analysis-progress">
                        <div className="progress-spinner" />
                        <h3 className="progress-title">Analyzing Media...</h3>
                        <p className="progress-status">Running ML detection pipeline</p>
                        <div className="progress-methods">
                            {ANALYSIS_STEPS.map((step, i) => (
                                <div className="progress-method-item" key={i}>
                                    <span className={i < progressStep ? "method-check" : "method-pending"}>
                                        {i < progressStep ? "✓" : "○"}
                                    </span>
                                    <span>{step}</span>
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                {/* RESULTS: Dashboard */}
                {state === "results" && result && (
                    <div className="results-section">
                        {/* BIG Verdict Banner */}
                        <div className={`verdict-banner ${result.overall_score >= 50
                            ? "verdict-banner-fake"
                            : "verdict-banner-real"
                            }`}>
                            <div className="verdict-banner-icon">
                                {result.overall_score >= 50 ? "🚨" : "✅"}
                            </div>
                            <div className="verdict-banner-text">
                                <h2 className="verdict-banner-label">
                                    {result.overall_score >= 50 ? "FAKE" : "REAL"}
                                </h2>
                                <p className="verdict-banner-sub">
                                    {result.overall_score >= 50
                                        ? `${result.overall_score}% probability of AI-generated or manipulated content`
                                        : `${result.real_percentage}% probability of authentic content`}
                                </p>

                                {result.total_fake_sum !== undefined && result.total_real_sum !== undefined && (
                                    <div className="verdict-sum-details" style={{ marginTop: '12px', fontSize: '0.95rem', opacity: 0.9, backgroundColor: 'rgba(0,0,0,0.2)', padding: '10px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.1)' }}>
                                        <strong>Sum Comparison:</strong> Fake Sum ({result.total_fake_sum}%) vs Real Sum ({result.total_real_sum}%)
                                    </div>
                                )}
                            </div>
                        </div>

                        {/* Overview Card */}
                        <div className="card results-overview">
                            <div className="score-circle-wrapper">
                                <div className="score-circle">
                                    <svg viewBox="0 0 200 200">
                                        <circle className="score-bg" cx="100" cy="100" r="88" />
                                        <circle
                                            cx="100"
                                            cy="100"
                                            r="88"
                                            stroke={getScoreColor(result.overall_score)}
                                            strokeDasharray={`${((result.overall_score >= 50 ? result.fake_percentage : result.real_percentage) / 100) * 553} 553`}
                                            style={{ transition: "stroke-dasharray 1.5s ease" }}
                                        />
                                    </svg>
                                    <div className="score-value-text">
                                        <div className="score-number" style={{ color: getScoreColor(result.overall_score) }}>
                                            {result.overall_score >= 50 ? result.fake_percentage : result.real_percentage}%
                                        </div>
                                        <div className="score-label">
                                            {result.overall_score >= 50 ? "Fake Probability" : "Real Probability"}
                                        </div>
                                    </div>
                                </div>
                                <span className={`verdict-badge ${getVerdictClass(result.overall_score)}`}>
                                    {result.verdict}
                                </span>
                            </div>

                            <div className="results-details">
                                <div className="result-detail-item">
                                    <span className="detail-label">🟢 Real Probability</span>
                                    <span className="detail-value" style={{ color: "var(--success)" }}>
                                        {result.real_percentage}%
                                    </span>
                                </div>
                                <div className="result-detail-item">
                                    <span className="detail-label">🔴 Fake Probability</span>
                                    <span className="detail-value" style={{ color: "var(--danger)" }}>
                                        {result.fake_percentage}%
                                    </span>
                                </div>
                                <div className="result-detail-item">
                                    <span className="detail-label">📎 Media Type</span>
                                    <span className="detail-value">{result.media_type?.toUpperCase()}</span>
                                </div>
                                <div className="result-detail-item">
                                    <span className="detail-label">🎯 Confidence</span>
                                    <span className="detail-value" style={{ textTransform: "capitalize" }}>
                                        {result.confidence}
                                    </span>
                                </div>
                                {result.filename && (
                                    <div className="result-detail-item">
                                        <span className="detail-label">📄 Filename</span>
                                        <span className="detail-value" style={{ fontSize: "0.9rem" }}>
                                            {result.filename}
                                        </span>
                                    </div>
                                )}
                                {result.frames_analyzed && (
                                    <div className="result-detail-item">
                                        <span className="detail-label">🎞️ Frames Analyzed</span>
                                        <span className="detail-value">{result.frames_analyzed}</span>
                                    </div>
                                )}
                            </div>
                        </div>

                        {/* Method Breakdown */}
                        <h3 className="methods-title">📋 Detection Method Breakdown</h3>
                        <div className="methods-grid">
                            {result.methods?.map((method, i) => {
                                const badgeStyle = getMethodBadgeStyle(method.score);
                                const isFake = method.score >= 50;
                                return (
                                    <div className="card method-card" key={i}>
                                        <div className="method-card-header">
                                            <span className="method-name">{method.method}</span>
                                            <span className="method-score-badge" style={badgeStyle}>
                                                {method.score}%
                                            </span>
                                        </div>
                                        <div className={`method-verdict-tag ${isFake ? "method-verdict-fake" : "method-verdict-real"}`}>
                                            {isFake ? "⚠️ FAKE" : "✅ REAL"}
                                        </div>
                                        <p className="method-description">{method.description}</p>
                                        <div className="method-bar-track">
                                            <div
                                                className="method-bar-fill"
                                                style={{
                                                    width: `${method.score}%`,
                                                    background: badgeStyle.color,
                                                }}
                                            />
                                        </div>
                                    </div>
                                );
                            })}
                        </div>

                        <button className="btn btn-outline btn-lg btn-new-analysis" onClick={resetState}>
                            ← New Analysis
                        </button>
                    </div>
                )}
            </div>
        </div>
    );
}
