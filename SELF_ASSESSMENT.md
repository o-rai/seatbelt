# Honest self-assessment: Seatbelt

**Name:** Jiwon Bae(jb5234), Michelle Lee(mjl2241)
**Team:** DSI Builders
**Date:** 12/11/2026

## 1. What we worked on

**Jiwon Bae(jb5234)**: I designed the architecture/pipeline on how multi-agents can interact to each other. In the code I connected the 6 dimensions to the agents. I also came up with the evaluation and reliability plan and built codes, kept the spec and design docs up to date, and ran the red-team tests.
-

## 2. What we learned

The two main things that we focused the most were the **architecture** and **evaluation**.
The first question was *why this has to be a multi-agent* rather than a single agent. Our answer was that each agent has different roles. The judges grade the target model, the pressure agent pushes back on answers, and the investigation agent reviews the results. The harder part was deciding how they interact (what can be parallel or sequential) and choosing where human review steps in.
Evaluation and security were the second hurdle. We thought the pipeline was safe, but the red-team tests showed holes, such as reworded injection. Evaluation was tricky because Seatbelt is an auditing tool, we had multiple judges and repeated grades to make sure the auditing is correct, but it's still hard to prove they're correct.
In the end, we learned that a multi-agent system is trustworthy on how the agents are connected, not just how well each agent performs.

-

## 3. How we would improve it
