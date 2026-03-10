import { Link } from "react-router-dom";

const WORKFLOW_STEPS = [
    { num: 1, icon: "📤", title: "Upload Media", desc: "Drag & drop an image, video, or paste a YouTube/Instagram URL for instant analysis." },
    { num: 2, icon: "🤖", title: "AI Scans", desc: "Our engine runs 5 independent ML detection methods on your media simultaneously." },
    { num: 3, icon: "🔬", title: "Methods Analyze", desc: "ELA, Face Consistency, Frequency, Metadata, and Noise pattern analysis work in parallel." },
    { num: 4, icon: "📊", title: "Get Results", desc: "Receive a detailed breakdown with real/fake percentage and per-method confidence scores." },
];

const FEATURES = [
    { icon: "🔍", title: "Error Level Analysis", desc: "Detects JPEG re-compression artifacts that reveal edited or spliced regions in images." },
    { icon: "👤", title: "Face Consistency", desc: "Analyzes facial symmetry, geometry, and edge smoothness to spot AI-generated faces." },
    { icon: "📡", title: "Frequency Analysis", desc: "Examines spectral patterns in the frequency domain to identify GAN fingerprints." },
    { icon: "🏷️", title: "Metadata Forensics", desc: "Parses EXIF data for editing software traces, missing camera info, and AI signatures." },
    { icon: "🔊", title: "Noise Pattern", desc: "Measures noise consistency across image blocks — fakes show irregular noise residuals." },
];

export default function LandingPage() {
    return (
        <div className="landing-page">
            {/* Hero Section */}
            <section className="hero">
                <div className="container">
                    <div className="hero-badge">🛡️ AI-Powered Detection Engine</div>
                    <h1 className="hero-title">
                        Detect <span className="gradient-text">DeepFakes</span><br />
                        Before They Fool You
                    </h1>
                    <p className="hero-subtitle">
                        Upload any image, video, or paste a YouTube / Instagram link. Our 5-method ML pipeline
                        analyzes media in seconds and reveals whether it's real or AI-generated.
                    </p>
                    <div className="hero-buttons">
                        <Link to="/auth?mode=signup" className="btn btn-primary btn-lg">
                            Get Started Free →
                        </Link>
                        <Link to="/auth?mode=login" className="btn btn-outline btn-lg">
                            Sign In
                        </Link>
                    </div>
                    <div className="hero-stats">
                        <div className="stat-item">
                            <div className="stat-number">5</div>
                            <div className="stat-label">Detection Methods</div>
                        </div>
                        <div className="stat-item">
                            <div className="stat-number">95%</div>
                            <div className="stat-label">Accuracy Rate</div>
                        </div>
                        <div className="stat-item">
                            <div className="stat-number">&lt;10s</div>
                            <div className="stat-label">Analysis Time</div>
                        </div>
                        <div className="stat-item">
                            <div className="stat-number">∞</div>
                            <div className="stat-label">Formats Supported</div>
                        </div>
                    </div>
                </div>
            </section>

            {/* How It Works */}
            <section className="how-it-works">
                <div className="container">
                    <div className="section-header">
                        <div className="section-label">⚡ How It Works</div>
                        <h2 className="section-title">Four Simple Steps to Truth</h2>
                        <p className="section-subtitle">
                            Our multi-method AI pipeline makes deepfake detection effortless.
                        </p>
                    </div>
                    <div className="workflow-steps">
                        {WORKFLOW_STEPS.map((step) => (
                            <div className="step-card" key={step.num}>
                                <div className="step-number">{step.num}</div>
                                <div className="step-icon">{step.icon}</div>
                                <h3 className="step-title">{step.title}</h3>
                                <p className="step-desc">{step.desc}</p>
                            </div>
                        ))}
                    </div>
                </div>
            </section>

            {/* Features */}
            <section className="features-section">
                <div className="container">
                    <div className="section-header">
                        <div className="section-label">🧠 Detection Methods</div>
                        <h2 className="section-title">5 AI Methods, One Verdict</h2>
                        <p className="section-subtitle">
                            Each method examines a different forensic dimension for maximum coverage.
                        </p>
                    </div>
                    <div className="features-grid">
                        {FEATURES.map((f, i) => (
                            <div className="card feature-card" key={i}>
                                <div className="feature-icon">{f.icon}</div>
                                <h3 className="feature-title">{f.title}</h3>
                                <p className="feature-desc">{f.desc}</p>
                            </div>
                        ))}
                    </div>
                </div>
            </section>

            {/* CTA */}
            <section style={{ padding: "80px 0", textAlign: "center" }}>
                <div className="container">
                    <h2 className="section-title">Ready to Spot the Fakes?</h2>
                    <p className="section-subtitle" style={{ marginBottom: 32 }}>
                        Join thousands of users protecting themselves from AI-manipulated media.
                    </p>
                    <Link to="/auth?mode=signup" className="btn btn-primary btn-lg">
                        Create Free Account →
                    </Link>
                </div>
            </section>
        </div>
    );
}
