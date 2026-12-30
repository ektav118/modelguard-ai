# ModelGuard AI walkthrough

## 0:00–0:30 · What it catches

Open the [published dashboard](https://ektav118.github.io/modelguard-ai/).
“ModelGuard evaluates changes to a support-email classifier. In this demo, one
prompt change routes all 15 billing emails to the general queue.”

## 0:30–1:15 · Show the failing PR

Open the [demo pull request](https://github.com/ektav118/modelguard-ai/pull/3)
and show the check on the deliberately broken commit. Open the HTML report and
show a duplicate-charge email whose expected and baseline categories are billing.
Point out that overall category accuracy fell from 100% to 73.3% in CI.
The separate run on the public dashboard went from 100% to 75%.

## 1:15–2:00 · Compare the metrics

Return to the dashboard and show the billing row alongside the summary panel.
“The average DeepEval score changed from 4.94 to 4.95 out of 5. The summaries still captured
the customer's request, even though routing broke. Individual summary scores
also changed, so the report shows both the mean and case-level changes.”

## 2:00–2:45 · Show monitoring

Open a monitoring run. Explain that daily evaluations save SQLite history on
a dedicated Git branch and that the seven-run average can surface gradual deterioration. Show the
waiting state if there are fewer than seven runs.

## 2:45–3:00 · Recap

“A prompt change can pass a quick manual review and still silently break routing.
With versioned cases, a PR check, and a case-level report, I can show which
behavior changed before the prompt reaches users.”
