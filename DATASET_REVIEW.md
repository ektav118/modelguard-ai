# Review of the 60-case ModelGuard dataset

The cases, expected categories, and reference summaries were generated with AI.
An AI-assisted rubric review checked all 60 cases for routing and source fidelity.

The routing rule is to follow the customer's main request. Charges, refunds,
and payment methods go to billing. Broken product behavior goes to technical.
Sign-in, access, permissions, and workspace ownership go to account. Product
questions and feature requests go to general.

All 60 category labels are defensible under that rule. Three boundaries are
especially useful when reviewing future prompt changes:

- **golden-003** mentions a crash, but the customer asks to reverse a duplicate
  charge. Billing is the right queue.
- **golden-038** could sound like a broken account switcher. The customer's
  main issue is access to an invited workspace, so account is appropriate.
- **golden-040** asks to transfer workspace ownership. Account covers ownership
  and permissions. This was the extra non-billing regression in the 60-case demo.

Three references could be made more precise in a future dataset revision:

| Case | Suggested reference summary |
|---|---|
| golden-010 | The customer is in Pacific Time and asks whether live chat is staffed on Saturdays. |
| golden-014 | The customer asks whether they can pay next month's invoice by bank transfer instead of card. |
| golden-032 | The customer reports that dragging a row duplicated it ten times. |

The existing references are adequate for a comparison. Use a new dataset
version for edits so the benchmark and its previous results remain reproducible.
