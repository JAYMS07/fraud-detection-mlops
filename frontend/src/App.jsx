import { useEffect, useState } from "react";

import {
  ShieldCheck,
  LayoutDashboard,
  ArrowLeftRight,
  BrainCircuit,
  Activity,
  Settings,
  Bell,
  Search,
  TrendingUp,
  TrendingDown,
  AlertTriangle,
  CheckCircle,
  Menu,
  ArrowUpRight,
} from "lucide-react";

import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from "recharts";

import "./App.css";
import "./backend-status.css";

const trendData = [
  { day: "Mon", transactions: 420, fraud: 35 },
  { day: "Tue", transactions: 510, fraud: 42 },
  { day: "Wed", transactions: 460, fraud: 28 },
  { day: "Thu", transactions: 620, fraud: 55 },
  { day: "Fri", transactions: 570, fraud: 39 },
  { day: "Sat", transactions: 730, fraud: 61 },
  { day: "Sun", transactions: 680, fraud: 48 },
];

const distribution = [
  { name: "Legitimate", value: 82 },
  { name: "Fraud", value: 18 },
];

const transactions = [
  { id: "TXN-10021", amount: "$2,450.00", location: "New York, US", status: "Legitimate", risk: "Low" },
  { id: "TXN-10022", amount: "$8,920.00", location: "London, UK", status: "Fraud", risk: "High" },
  { id: "TXN-10023", amount: "$340.00", location: "Mumbai, IN", status: "Legitimate", risk: "Low" },
  { id: "TXN-10024", amount: "$5,600.00", location: "Unknown", status: "Fraud", risk: "High" },
  { id: "TXN-10025", amount: "$1,200.00", location: "Toronto, CA", status: "Legitimate", risk: "Low" },
];

function App() {
  const [backendStatus, setBackendStatus] = useState("Checking...");

  useEffect(() => {
    fetch("http://127.0.0.1:8000/health")
      .then((response) => {
        if (!response.ok) throw new Error("Backend unavailable");
        return response.json();
      })
      .then((data) => {
        setBackendStatus(
          data.model_loaded ? "Model Ready" : "API Connected - Model Not Loaded"
        );
      })
      .catch(() => {
        setBackendStatus("Backend Offline");
      });
  }, []);

  return (
    <div>
      <div className="backend-status">
        Backend: {backendStatus}
      </div>

      <div className="dashboard">
        {/* Sidebar */}
        <aside className="sidebar">
          <div className="brand">
            <div className="brand-icon">
              <ShieldCheck size={25} />
            </div>
            <div>
              <h2>FraudGuard</h2>
              <span>ML Intelligence</span>
            </div>
          </div>

          <div className="nav-section">
            <p className="nav-label">MAIN MENU</p>

            <a className="nav-item active" href="#overview">
              <LayoutDashboard size={19} /> Overview
            </a>

            <a className="nav-item" href="#transactions">
              <ArrowLeftRight size={19} /> Transactions
            </a>

            <a className="nav-item" href="#prediction">
              <BrainCircuit size={19} /> Predictions
            </a>

            <a className="nav-item" href="#monitoring">
              <Activity size={19} /> Model Monitoring
            </a>
          </div>

          <div className="sidebar-bottom">
            <a className="nav-item" href="#settings">
              <Settings size={19} /> Settings
            </a>

            <div className="user-profile">
              <div className="avatar">JD</div>
              <div>
                <strong>Dashboard Admin</strong>
                <span>ML Administrator</span>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Content */}
        <main className="main-content">
          <header className="topbar">
            <div className="page-heading">
              <button className="mobile-menu"><Menu size={21} /></button>
              <div>
                <h1>Overview</h1>
                <p>Welcome back. Here's your fraud detection overview.</p>
              </div>
            </div>

            <div className="top-actions">
              <div className="search-box">
                <Search size={17} />
                <input placeholder="Search transactions..." />
              </div>
              <button className="icon-button">
                <Bell size={19} />
              </button>
              <div className="top-avatar">JD</div>
            </div>
          </header>

          <section className="content" id="overview">
            <div className="section-heading">
              <div>
                <h2>Dashboard Overview</h2>
                <p>Monitor your transaction activity and fraud detection performance.</p>
              </div>
              <span className="date-label">Last 7 days</span>
            </div>

            {/* Statistics */}
            <div className="stats-grid">
              <StatCard
                title="Total Transactions"
                value="24,580"
                change="+12.8%"
                icon={<ArrowLeftRight size={21} />}
                positive
              />

              <StatCard
                title="Fraud Detected"
                value="1,284"
                change="+8.2%"
                icon={<AlertTriangle size={21} />}
                warning
              />

              <StatCard
                title="Legitimate Transactions"
                value="23,296"
                change="+10.4%"
                icon={<CheckCircle size={21} />}
                positive
              />

              <StatCard
                title="Fraud Rate"
                value="5.22%"
                change="-1.4%"
                icon={<TrendingDown size={21} />}
                positive
              />
            </div>

            {/* Charts */}
            <div className="charts-grid">
              <div className="panel trend-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Transaction Activity</h3>
                    <p>Transaction volume over the last seven days</p>
                  </div>
                  <span className="chart-tag">Weekly</span>
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={trendData}>
                      <defs>
                        <linearGradient id="transactionGradient" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                        </linearGradient>
                      </defs>

                      <CartesianGrid strokeDasharray="3 3" stroke="#252b3b" vertical={false} />
                      <XAxis dataKey="day" stroke="#737d91" />
                      <YAxis stroke="#737d91" />
                      <Tooltip contentStyle={{ background: "#171d2b", border: "1px solid #30384b", borderRadius: "8px" }} />

                      <Area
                        type="monotone"
                        dataKey="transactions"
                        stroke="#818cf8"
                        fill="url(#transactionGradient)"
                        strokeWidth={2}
                      />

                      <Area
                        type="monotone"
                        dataKey="fraud"
                        stroke="#f87171"
                        fill="none"
                        strokeWidth={2}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>

                <div className="chart-legend">
                  <span><i className="legend-blue"></i> Transactions</span>
                  <span><i className="legend-red"></i> Fraud cases</span>
                </div>
              </div>

              <div className="panel distribution-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Transaction Distribution</h3>
                    <p>Fraud vs legitimate transactions</p>
                  </div>
                </div>

                <div className="pie-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={distribution}
                        dataKey="value"
                        nameKey="name"
                        innerRadius={67}
                        outerRadius={95}
                        paddingAngle={4}
                      >
                        <Cell fill="#6366f1" />
                        <Cell fill="#f87171" />
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>

                  <div className="pie-center">
                    <strong>82%</strong>
                    <span>Legitimate</span>
                  </div>
                </div>

                <div className="distribution-legend">
                  <div><i className="legend-blue"></i> Legitimate <strong>82%</strong></div>
                  <div><i className="legend-red"></i> Fraud <strong>18%</strong></div>
                </div>
              </div>
            </div>

            {/* Transactions */}
            <div className="panel transactions-panel" id="transactions">
              <div className="panel-heading">
                <div>
                  <h3>Recent Transactions</h3>
                  <p>Latest transaction classification results</p>
                </div>
                <button className="view-button">View all <ArrowUpRight size={15} /></button>
              </div>

              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>Transaction ID</th>
                      <th>Amount</th>
                      <th>Location</th>
                      <th>Status</th>
                      <th>Risk Level</th>
                    </tr>
                  </thead>

                  <tbody>
                    {transactions.map((transaction) => (
                      <tr key={transaction.id}>
                        <td className="transaction-id">{transaction.id}</td>
                        <td>{transaction.amount}</td>
                        <td>{transaction.location}</td>
                        <td>
                          <span className={`status ${transaction.status.toLowerCase()}`}>
                            {transaction.status}
                          </span>
                        </td>
                        <td>
                          <span className={`risk ${transaction.risk.toLowerCase()}`}>
                            {transaction.risk}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Model Status */}
            <div className="model-status" id="monitoring">
              <div className="model-icon"><BrainCircuit size={22} /></div>
              <div className="model-info">
                <strong>XGBoost Fraud Detection Model</strong>
                <span>Backend: {backendStatus}</span>
              </div>
              <span className="demo-badge">DEMO DATA</span>
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}

function StatCard({ title, value, change, icon, positive, warning }) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <span>{title}</span>
        <div className={`stat-icon ${warning ? "warning" : ""}`}>{icon}</div>
      </div>

      <h2>{value}</h2>

      <div className={`stat-change ${positive ? "positive" : "negative"}`}>
        {positive ? <TrendingUp size={14} /> : <TrendingDown size={14} />}
        <strong>{change}</strong>
        <span>vs previous period</span>
      </div>
    </div>
  );
}

export default App;
