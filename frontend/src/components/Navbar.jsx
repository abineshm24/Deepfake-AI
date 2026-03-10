import { Link, useNavigate, useLocation } from "react-router-dom";

export default function Navbar() {
    const navigate = useNavigate();
    const location = useLocation();
    const user = JSON.parse(localStorage.getItem("user") || "null");
    const isOnDashboard = location.pathname === "/dashboard";

    const handleLogout = () => {
        localStorage.removeItem("token");
        localStorage.removeItem("user");
        navigate("/");
    };

    return (
        <nav className="navbar">
            <div className="container">
                <Link to="/" className="nav-logo">
                    <span className="logo-icon">🛡️</span>
                    <span>Deep<span className="highlight">Fake</span>.ai</span>
                </Link>
                <div className="nav-links">
                    {user && isOnDashboard ? (
                        <>
                            <span style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>
                                Hi, {user.name}
                            </span>
                            <button className="btn btn-sm" onClick={handleLogout}
                                style={{ color: "var(--text-muted)" }}>
                                Logout
                            </button>
                        </>
                    ) : (
                        <>
                            <Link to="/auth?mode=login" className="btn btn-outline btn-sm">
                                Sign In
                            </Link>
                            <Link to="/auth?mode=signup" className="btn btn-primary btn-sm">
                                Get Started
                            </Link>
                        </>
                    )}
                </div>
            </div>
        </nav>
    );
}
