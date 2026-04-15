document.addEventListener("DOMContentLoaded", () => {
  const sales = JSON.parse(document.getElementById("salesData").textContent || "{}");
  const dishes = JSON.parse(document.getElementById("dishData").textContent || "{}");
  const payments = JSON.parse(document.getElementById("paymentData").textContent || "{}");

  if (Object.keys(sales).length === 0) return;

  // Line chart: daily sales
  new Chart(document.getElementById("salesTrend"), {
    type: "line",
    data: {
      labels: Object.keys(sales),
      datasets: [{
        label: "Sales (₹)",
        data: Object.values(sales),
        borderColor: "#38bdf8",
        backgroundColor: "rgba(56,189,248,0.1)",
        tension: 0.3,
        fill: true
      }]
    },
    options: {
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
      scales: {
        x: { ticks: { color: "#e2e8f0" } },
        y: { ticks: { color: "#e2e8f0" } }
      }
    }
  });

  // Bar chart: top dishes
  new Chart(document.getElementById("topDishes"), {
    type: "bar",
    data: {
      labels: Object.keys(dishes),
      datasets: [{
        label: "Orders",
        data: Object.values(dishes),
        backgroundColor: "#22c55e"
      }]
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#e2e8f0" } },
        y: { ticks: { color: "#e2e8f0" } }
      }
    }
  });

  // Doughnut chart: payment methods
  new Chart(document.getElementById("paymentMethod"), {
    type: "doughnut",
    data: {
      labels: Object.keys(payments),
      datasets: [{
        data: Object.values(payments),
        backgroundColor: ["#3b82f6", "#f97316", "#a855f7", "#22c55e", "#eab308"]
      }]
    },
    options: {
      plugins: { legend: { labels: { color: "#e2e8f0" } } }
    }
  });
});
