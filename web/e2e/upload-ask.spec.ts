import path from "node:path";
import { expect, test } from "@playwright/test";

const FIXTURE = path.resolve(process.cwd(), "e2e", "fixtures", "attention.pdf");

test("upload a paper, then ask a question and get a cited answer", async ({ page }) => {
  // 1. Upload a PDF on the library page.
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Library" })).toBeVisible();
  await page.locator('input[type="file"]').setInputFiles(FIXTURE);

  // 2. Wait for the ingest pipeline (extract -> chunk -> embed -> index) to finish.
  await expect(page.getByText("Ready")).toBeVisible({ timeout: 90_000 });

  // 3. Ask a question on the chat page.
  await page.getByRole("link", { name: "Chat" }).click();
  await expect(page.getByRole("heading", { name: "Chat" })).toBeVisible();
  await page.getByRole("textbox").fill("What is self-attention?");
  await page.getByRole("button", { name: "Send" }).click();

  // 4. The streamed answer cites source [1], rendered as a clickable button, and the
  //    source appears in the (visible) Sources panel.
  const citation = page.getByRole("button", { name: "Show source 1" });
  await expect(citation).toBeVisible({ timeout: 30_000 });

  const sources = page.locator('aside[aria-label="Cited sources"]:visible');
  await expect(sources.getByRole("heading", { name: "Sources" })).toBeVisible();

  // 5. Clicking the citation keeps its source on screen (it scrolls into / highlights it).
  await citation.click();
  await expect(sources.getByText(/^p\./).first()).toBeVisible();
});
