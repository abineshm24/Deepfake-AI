import { useState, useEffect } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { signup, login } from "../api/analyze";

export default function AuthPage() {
    const navigate = useNavigate();
    const [searchParams] = useSearchParams();
    const initialMode = searchParams.get("mode") === "login" ? "login" : "signup";

    const [mode, setMode] = useState(initialMode);
    const [name, setName] = useState("");
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [error, setError] = useState("");
    const [loading, setLoading] = useState(false);

    // If already logged in, redirect straight to dashboard
    useEffect(() => {
        const token = localStorage.getItem("token");
        if (token) {
            navigate("/dashboard", { replace: true });
        }
    }, [navigate]);

    const handleSubmit = async (e) => {
        e.preventDefault();
        setError("");
        setLoading(true);

        try {
            let result;
            if (mode === "signup") {
                if (!name.trim()) {
                    setError("Please enter your name");
                    setLoading(false);
                    return;
                }
                result = await signup(name, email, password);
            } else {
                result = await login(email, password);
            }

            localStorage.setItem("token", result.token);
            localStorage.setItem("user", JSON.stringify(result.user));
            navigate("/dashboard", { replace: true });
        } catch (err) {
            setError(err.message || "Something went wrong");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="auth-page">
            <div className="auth-container">
                <div className="auth-card">
                    <div className="auth-header">
                        <h2>{mode === "signup" ? "Create Account" : "Welcome Back"}</h2>
                        <p>
                            {mode === "signup"
                                ? "Start detecting deepfakes in seconds"
                                : "Sign in to your account"}
                        </p>
                    </div>

                    {error && <div className="auth-error">{error}</div>}

                    <form onSubmit={handleSubmit}>
                        {mode === "signup" && (
                            <div className="form-group">
                                <label htmlFor="name">Full Name</label>
                                <input
                                    id="name"
                                    className="form-input"
                                    type="text"
                                    placeholder="John Doe"
                                    value={name}
                                    onChange={(e) => setName(e.target.value)}
                                    required
                                />
                            </div>
                        )}

                        <div className="form-group">
                            <label htmlFor="email">Email Address</label>
                            <input
                                id="email"
                                className="form-input"
                                type="email"
                                placeholder="you@example.com"
                                value={email}
                                onChange={(e) => setEmail(e.target.value)}
                                required
                            />
                        </div>

                        <div className="form-group">
                            <label htmlFor="password">Password</label>
                            <input
                                id="password"
                                className="form-input"
                                type="password"
                                placeholder="••••••••"
                                value={password}
                                onChange={(e) => setPassword(e.target.value)}
                                required
                                minLength={6}
                            />
                        </div>

                        <button
                            type="submit"
                            className="btn btn-primary auth-submit"
                            disabled={loading}
                        >
                            {loading
                                ? "Please wait..."
                                : mode === "signup"
                                    ? "Create Account"
                                    : "Sign In"}
                        </button>
                    </form>

                    <div className="auth-toggle">
                        {mode === "signup" ? "Already have an account?" : "Don't have an account?"}
                        <button
                            onClick={() => {
                                setMode(mode === "signup" ? "login" : "signup");
                                setError("");
                            }}
                        >
                            {mode === "signup" ? "Sign In" : "Sign Up"}
                        </button>
                    </div>
                </div>
            </div>
        </div>
    );
}
