// Chart references
let eloChart = null;
let mainLossChart = null;
let exploitersLossChart = null;
let rewardChart = null;

// Clean theme colors
const colors = {
    mainAgent: '#3b82f6',     // Blue
    mainExploiter: '#ef4444', // Red
    leagueExploiter: '#10b981', // Green
    gridLines: 'rgba(255, 255, 255, 0.04)',
    text: '#94a3b8'
};

// Common chart options
const baseChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            display: true,
            labels: {
                color: colors.text,
                font: { family: 'Inter', size: 11 },
                boxWidth: 10,
                boxHeight: 10,
                usePointStyle: true
            }
        },
        tooltip: {
            mode: 'index',
            intersect: false,
            backgroundColor: '#0f172a',
            titleColor: '#e2e8f0',
            bodyColor: '#cbd5e1',
            borderColor: 'rgba(255, 255, 255, 0.08)',
            borderWidth: 1,
            bodyFont: { family: 'Inter' },
            titleFont: { family: 'Inter', weight: 'bold' }
        }
    },
    scales: {
        x: {
            grid: { color: colors.gridLines },
            ticks: { color: colors.text, font: { family: 'Inter', size: 10 } }
        },
        y: {
            grid: { color: colors.gridLines },
            ticks: { color: colors.text, font: { family: 'Inter', size: 10 } }
        }
    }
};

async function fetchStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        updateUI(data);
    } catch (error) {
        console.error("Error fetching stats:", error);
    }
}

function updateUI(data) {
    updateLeaderboard(data.elos);
    updateMatchFeed(data.matches);
    updateCharts(data);
}

function updateLeaderboard(elos) {
    const tbody = document.querySelector('#leaderboard-table tbody');
    tbody.innerHTML = '';
    
    // Sort agents by ELO descending
    const sorted = Object.entries(elos).sort((a, b) => b[1] - a[1]);
    
    sorted.forEach(([name, elo], index) => {
        const row = document.createElement('tr');
        
        // Check if active or historical checkpoint
        const isHistorical = name.includes('_v');
        const nameClass = isHistorical ? 'agent-name historical' : 'agent-name active';
        
        row.innerHTML = `
            <td><span class="rank-badge">${index + 1}</span></td>
            <td><span class="${nameClass}">${name}</span></td>
            <td class="text-right"><span class="elo-value">${elo}</span></td>
        `;
        tbody.appendChild(row);
    });
}

function updateMatchFeed(matches) {
    const tbody = document.querySelector('#matches-table tbody');
    tbody.innerHTML = '';
    
    // Show latest matches first
    const reversedMatches = [...matches].reverse().slice(0, 10);
    
    if (reversedMatches.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="text-center" style="color: #64748b; padding: 20px;">No duels simulated yet. Evaluation matches run every 10 steps.</td></tr>';
        return;
    }
    
    reversedMatches.forEach(match => {
        const row = document.createElement('tr');
        
        const p0Badge = match.p0 === 'MainAgent' ? 'blue' : (match.p1 === 'MainAgent' ? 'red' : 'neutral');
        const p1Badge = match.p1 === 'MainExploiter' ? 'red' : 'neutral';
        
        let winnerText = 'DRAW';
        let winnerClass = 'badge neutral';
        if (match.winner === 0) {
            winnerText = match.p0;
            winnerClass = `badge ${match.p0 === 'MainAgent' ? 'blue' : 'neutral'}`;
        } else if (match.winner === 1) {
            winnerText = match.p1;
            winnerClass = `badge ${match.p1 === 'MainExploiter' ? 'red' : 'neutral'}`;
        }
        
        row.innerHTML = `
            <td>
                <div class="vs-container">
                    <span class="badge ${p0Badge}">${match.p0}</span>
                    <span class="vs-text">VS</span>
                    <span class="badge ${p1Badge}">${match.p1}</span>
                </div>
            </td>
            <td><span class="${winnerClass}">${winnerText}</span></td>
            <td>${match.turns}</td>
            <td class="text-right" style="font-family: monospace;">P0: ${match.p0_troops} | P1: ${match.p1_troops}</td>
        `;
        tbody.appendChild(row);
    });
}

function createGradient(ctx, color) {
    const gradient = ctx.createLinearGradient(0, 0, 0, 200);
    gradient.addColorStop(0, color.replace('1)', '0.15)'));
    gradient.addColorStop(1, color.replace('1)', '0.0)'));
    return gradient;
}

function updateCharts(data) {
    // Extract training step logs
    const logs = data.training_logs || [];
    const steps = logs.map(l => l.step);
    
    // Extract ELO history
    const history = data.history || [];
    const eloSteps = history.map(h => h.step);
    
    const mainAgentElos = history.map(h => h.elos["MainAgent"] || 1000.0);
    const mainExploiterElos = history.map(h => h.elos["MainExploiter"] || 1000.0);
    const leagueExploiterElos = history.map(h => h.elos["LeagueExploiter"] || 1000.0);

    // 1. ELO Chart
    if (!eloChart) {
        const ctxElo = document.getElementById('elo-chart').getContext('2d');
        eloChart = new Chart(ctxElo, {
            type: 'line',
            data: {
                labels: eloSteps,
                datasets: [
                    {
                        label: 'MainAgent ELO',
                        data: mainAgentElos,
                        borderColor: colors.mainAgent,
                        tension: 0.4,
                        borderWidth: 2,
                        pointRadius: 1
                    },
                    {
                        label: 'MainExploiter ELO',
                        data: mainExploiterElos,
                        borderColor: colors.mainExploiter,
                        tension: 0.4,
                        borderWidth: 2,
                        pointRadius: 1
                    },
                    {
                        label: 'LeagueExploiter ELO',
                        data: leagueExploiterElos,
                        borderColor: colors.leagueExploiter,
                        tension: 0.4,
                        borderWidth: 2,
                        pointRadius: 1
                    }
                ]
            },
            options: baseChartOptions
        });
    } else {
        eloChart.data.labels = eloSteps;
        eloChart.data.datasets[0].data = mainAgentElos;
        eloChart.data.datasets[1].data = mainExploiterElos;
        eloChart.data.datasets[2].data = leagueExploiterElos;
        eloChart.update();
    }

    // 2. Main Agent Loss Chart
    if (!mainLossChart) {
        const ctxMainLoss = document.getElementById('main-loss-chart').getContext('2d');
        mainLossChart = new Chart(ctxMainLoss, {
            type: 'line',
            data: {
                labels: steps,
                datasets: [
                    {
                        label: 'MainAgent Loss',
                        data: logs.map(l => l.loss_m),
                        borderColor: colors.mainAgent,
                        fill: true,
                        backgroundColor: createGradient(ctxMainLoss, 'rgba(59, 130, 246, 1)'),
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    }
                ]
            },
            options: baseChartOptions
        });
    } else {
        mainLossChart.data.labels = steps;
        mainLossChart.data.datasets[0].data = logs.map(l => l.loss_m);
        mainLossChart.update();
    }

    // 3. Exploiters Loss Chart
    if (!exploitersLossChart) {
        const ctxExpLoss = document.getElementById('exploiters-loss-chart').getContext('2d');
        exploitersLossChart = new Chart(ctxExpLoss, {
            type: 'line',
            data: {
                labels: steps,
                datasets: [
                    {
                        label: 'MainExploiter Loss',
                        data: logs.map(l => l.loss_e),
                        borderColor: colors.mainExploiter,
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    },
                    {
                        label: 'LeagueExploiter Loss',
                        data: logs.map(l => l.loss_l),
                        borderColor: colors.leagueExploiter,
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    }
                ]
            },
            options: baseChartOptions
        });
    } else {
        exploitersLossChart.data.labels = steps;
        exploitersLossChart.data.datasets[0].data = logs.map(l => l.loss_e);
        exploitersLossChart.data.datasets[1].data = logs.map(l => l.loss_l);
        exploitersLossChart.update();
    }

    // 4. Rewards Chart
    if (!rewardChart) {
        const ctxReward = document.getElementById('reward-chart').getContext('2d');
        rewardChart = new Chart(ctxReward, {
            type: 'line',
            data: {
                labels: steps,
                datasets: [
                    {
                        label: 'MainAgent',
                        data: logs.map(l => l.rew_m),
                        borderColor: colors.mainAgent,
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    },
                    {
                        label: 'MainExploiter',
                        data: logs.map(l => l.rew_e),
                        borderColor: colors.mainExploiter,
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    },
                    {
                        label: 'LeagueExploiter',
                        data: logs.map(l => l.rew_l),
                        borderColor: colors.leagueExploiter,
                        tension: 0.4,
                        borderWidth: 1.5,
                        pointRadius: 0
                    }
                ]
            },
            options: baseChartOptions
        });
    } else {
        rewardChart.data.labels = steps;
        rewardChart.data.datasets[0].data = logs.map(l => l.rew_m);
        rewardChart.data.datasets[1].data = logs.map(l => l.rew_e);
        rewardChart.data.datasets[2].data = logs.map(l => l.rew_l);
        rewardChart.update();
    }
}

// Initial fetch and start interval
fetchStats();
setInterval(fetchStats, 1500);
