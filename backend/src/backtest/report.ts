import fs from "node:fs";
import path from "node:path";

export interface BacktestRow {
  date: string;
  run: string;
  score: number;
  spend_inr: number;
  expected_low: number | null;
  expected_mid: number | null;
  expected_high: number | null;
  in_range: boolean | null;
  creators_count: number;
}

export interface BacktestReportMeta {
  split: "tuning" | "final";
  gitCommit: string | null;
  generatedAt: string;
  useStubs: boolean;
}

export function writeBacktestReport(
  rows: BacktestRow[],
  meta: BacktestReportMeta,
  reportDir: string
): { csvPath: string; mdPath: string } {
  fs.mkdirSync(reportDir, { recursive: true });

  // 1. Write results.csv
  const csvHeaders = [
    "date",
    "run",
    "score",
    "spend_inr",
    "expected_low",
    "expected_mid",
    "expected_high",
    "in_range",
    "creators_count",
  ];
  const csvLines = [csvHeaders.join(",")];
  for (const r of rows) {
    csvLines.push(
      [
        r.date,
        r.run,
        r.score,
        r.spend_inr,
        r.expected_low ?? "",
        r.expected_mid ?? "",
        r.expected_high ?? "",
        r.in_range === null ? "" : r.in_range ? "true" : "false",
        r.creators_count,
      ].join(",")
    );
  }
  const csvPath = path.join(reportDir, "results.csv");
  fs.writeFileSync(csvPath, csvLines.join("\n") + "\n", "utf8");

  // 2. Summarize by run
  const runs = Array.from(new Set(rows.map((r) => r.run)));
  const dates = Array.from(new Set(rows.map((r) => r.date))).sort();

  const summaryLines: string[] = [
    `# Spend It Right — Backtest Results (${meta.split})`,
    "",
    `- Generated: ${meta.generatedAt}`,
    `- Split: \`${meta.split}\``,
    `- Stubs: \`${meta.useStubs}\``,
    ...(meta.gitCommit ? [`- Git Commit: \`${meta.gitCommit}\``] : []),
    "",
    "## Summary by Run",
    "",
    "| Run | Total Score | Total Spend (INR) | In-Range Rate |",
    "| :--- | ---: | ---: | ---: |",
  ];

  for (const run of runs) {
    const runRows = rows.filter((r) => r.run === run);
    const totalScore = runRows.reduce((s, r) => s + r.score, 0);
    const totalSpend = runRows.reduce((s, r) => s + r.spend_inr, 0);
    const rangeRows = runRows.filter((r) => r.in_range !== null);
    const inRangeCount = rangeRows.filter((r) => r.in_range === true).length;
    const rate =
      rangeRows.length > 0
        ? `${inRangeCount}/${rangeRows.length} (${Math.round((inRangeCount / rangeRows.length) * 100)}%)`
        : "N/A";
    summaryLines.push(
      `| ${run} | ${totalScore.toLocaleString("en-IN")} | ${totalSpend.toLocaleString("en-IN")} | ${rate} |`
    );
  }

  // 3. Per-date breakdown
  summaryLines.push(
    "",
    "## Per-Date Breakdown",
    "",
    "| Date | Run | Score | Spend (INR) | Expected Range | In Range |",
    "| :--- | :--- | ---: | ---: | :--- | :--- |"
  );

  for (const r of rows) {
    const rangeStr =
      r.expected_low !== null && r.expected_high !== null
        ? `${r.expected_low.toLocaleString("en-IN")} – ${r.expected_high.toLocaleString("en-IN")}`
        : "N/A";
    const inRangeStr = r.in_range === null ? "N/A" : r.in_range ? "Yes" : "No";
    summaryLines.push(
      `| ${r.date} | ${r.run} | ${r.score.toLocaleString("en-IN")} | ${r.spend_inr.toLocaleString("en-IN")} | ${rangeStr} | ${inRangeStr} |`
    );
  }

  // 4. Losing dates (where full lost to either baseline)
  const losingDates: string[] = [];
  for (const date of dates) {
    const full = rows.find((r) => r.date === date && r.run === "full");
    const mf = rows.find((r) => r.date === date && r.run === "most_followed");
    const pb = rows.find((r) => r.date === date && r.run === "planner_baseline");
    if (!full) continue;
    const lostTo: string[] = [];
    if (mf && full.score < mf.score) lostTo.push(`most_followed (${mf.score})`);
    if (pb && full.score < pb.score) lostTo.push(`planner_baseline (${pb.score})`);
    if (lostTo.length > 0) {
      losingDates.push(`- **${date}**: full (${full.score}) lost to ${lostTo.join(", ")}`);
    }
  }

  summaryLines.push("", "## Losing Dates", "");
  if (losingDates.length === 0) {
    summaryLines.push("None — `full` beat or matched both baselines on all dates.");
  } else {
    summaryLines.push(...losingDates);
  }

  const mdPath = path.join(reportDir, "results.md");
  fs.writeFileSync(mdPath, summaryLines.join("\n") + "\n", "utf8");

  return { csvPath, mdPath };
}