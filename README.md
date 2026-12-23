# BreedAPI Data Assistant

[![GitHub clones since Dec 8, 2026](https://raw.githubusercontent.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/clone-stats/clones.svg)](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/blob/clone-stats/clones.csv)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/BrAPI-breeding-data-assistant/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/BrAPI-breeding-data-assistant)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/BrAPI-breeding-data-assistant/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/BrAPI-breeding-data-assistant)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/BrAPI-breeding-data-assistant/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968582296 "Add a public thumbs-up reaction to this project's comment")

**Ask questions about breeding data in everyday language. Review the evidence before using the answer.**

BreedAPI Chat Agent helps breeders and agricultural engineers find studies, explore recorded traits, and summarize measurements through a chat website. The demonstration opens on **SweetPotatoBase**.

The demonstration runs on **Hugging Face Spaces** and opens in your web browser. No software installation is needed.

**[Open the demonstration](https://huggingface.co/spaces/bidhanghimire/brapi-breeding-assistant)**

**Try one trial.** [Check a sweetpotato mean](docs/check-a-result.md) against its sample size and rating scale. The guide includes a worked example with a zero and a missing score. [Share what you could verify or where you got stuck](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/issues/new?template=research_feedback.yml).

## What can I ask?

| What you want to know | Example question |
| --- | --- |
| Find studies from a season | “Which studies have a 2026 season?” |
| Count listed locations | “How many locations are in the catalog?” |
| Summarize a recorded trait | “In study [study name or ID], what is the mean of [exact trait name]?” |
| Check data completeness | “In study [study name or ID], how many measurements are missing for [exact trait name]?” |

Replace the text in square brackets with names from your database. Begin with **one study and one trait**. Exact names help distinguish similar studies and measurements.

The assistant provides descriptive results, such as counts, means and missing-data summaries. These can help you understand the evidence available for breeding decisions. The current version does not perform genetic evaluation or recommend which parents to cross or which lines to advance. A mean across recorded observations is not an adjusted breeding value.

## Use the assistant

Open **Breeding database** above the chat to check which source you can query. The public demo reads **SweetPotatoBase**. When checked on December 23, 2026, **CassavaBase**, **YamBase** and **MusaBase** required login and permission for their BrAPI study and trait catalogs. The menu marks these sources **Access required**. Choosing one leaves the active database, draft, chat and report unchanged. Never enter credentials in the chat.

Each tab uses one database at a time. **Full report** identifies the source. If multiple sources are available, copy the report before switching. A switch clears the conversation, draft and report in that tab. Each source has its own catalogs and approvals. Finish a pending request or use **New question** to end it before switching. **New question** keeps your current database.

1. **Ask your question.** Open the demonstration and type in the Assistant tab. Answer any clarification questions in the chat.
2. **Review the proposed request.** Check the database, study, trait and scope. Choose **Approve** when they match your question. The first question may also ask to prepare a catalog: a list of available studies and traits.
3. **Check the retrieved data.** When prompted, open **Full report → Data preview** to check the table names, sample rows and completeness notes. Choose **Continue to analysis** when you are satisfied. The preview is a sample, not every row.
4. **Read the result and its evidence.** Open **Full report · sources & methods** below the conversation. Chat may round a mean for readability. Expand the sections to check the original calculation, sample size, units, limitations and earlier requests.
5. **Record your review.** Choose **Accept** or **Reject**. Acceptance records your review; it does not certify scientific correctness. Use the copy button under **Copy complete report** to save this question’s evidence before starting another question.

Choose **Cancel** to stop a pending request or **New question** to begin again. Changing to a different study or trait may require a new request and approval. A request waiting for your reply expires after 15 minutes.

The **FAQ & How to use** tab contains examples and help, including the data sharing policy.

## How it works

![Workflow showing the Coordinator, Data Retriever and Data Analyst agents, MCP, BrAPI-compliant databases, and human-in-the-loop verification](docs/images/workflow.png)

Three AI agent roles work together, with **human-in-the-loop verification**:

| Role | What it does |
| --- | --- |
| **Coordinator agent** | Interprets your question, proposes a plan, asks for clarification and chooses the next specialist action. |
| **Data Retriever agent** | Selects permitted tools to retrieve the approved breeding data. |
| **Data Analyst agent** | Selects supported calculations and explains their results using the retrieved evidence. |

The app uses the **Model Context Protocol (MCP)** to give the agents access to a shared set of retrieval and analysis tools. The retrieval tools connect to **BrAPI-compliant databases**. BrAPI, the Breeding API, is the common interface through which participating databases make breeding records available to software.

A workflow controller checks each proposed action and enforces your approvals and the request limits. An agent cannot grant itself permission. The shared MCP service runs within the hosted application; you do not need to host a separate service. OpenAI’s GPT-6.2 Sol handles every model request, from classifying a question to planning, retrieval and analysis. Python tools perform the calculations.

Some simple catalog questions can be answered directly from the catalog. Every question does not need every agent or an analysis step.

## How to read units

The assistant checks each variable's recorded unit, scale name, explicit unit phrases in its variable and trait names, and a [reviewed set of Sweetpotato Trait Ontology scales](brapi_assistant/catalog/sweetpotato_scales.py). It uses exact CO_331 variable identifiers. A local database ID, a value's magnitude or a word such as “yield” cannot establish the unit.

Check the source beside the answer and in **Full report**. A label such as `mg/100 g` keeps its denominator. A rating such as a 1–9 scale is shown separately from measurement units. Source records and observation values stay unchanged. The assistant performs no unit conversion.

When sources disagree, the assistant flags the conflict and withholds the unit. Check the variable definition and protocol with the database curator before using such a result. Same-trait comparisons reject incompatible units and a known unit paired with a missing one. Use thresholds in the recorded unit.

## Data sharing and saving results

Your messages and relevant database excerpts are sent to OpenAI, sometimes before you approve a database request, and run records are saved on the hosting server. Share only information your program permits, and copy the full report for your records; starting a new question does not delete saved server records.

## Using the code

You can use and adapt this software's code as a starting point for your own breeding-data chat assistant. A new database connection needs appropriate access permission and compatibility checks, and the resulting answers should be checked against known records before use.

To run the tests, install `requirements.txt` and `requirements-dev.txt`, then run `python -m pytest` in this folder. The tests run offline: they use scripted model replies and a fake database, and they block network access outside your computer.

This software is available under the [MIT License](LICENSE). Database data and third-party libraries retain their own terms.

## Citing this project

If you use this software, its code or its outputs in research, **please cite this repository**. Include the version or commit you used so that others can identify the same software.

Suggested citation:

> Ghimire, B. (2026). *BreedAPI Chat Agent* [Computer software]. GitHub. https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant

GitHub's **Cite this repository** option provides a citation you can copy; add the release or commit used in your study.

Also cite the original breeding database and datasets according to their citation requirements. Citing this software does not replace crediting the people who generated the data.

## Version 1.3

All model calls use `gpt-6.2-sol` through the OpenAI Responses API with medium reasoning effort. The approval steps and calculation tools remain the same. The benchmark below measured Luna on version 1.1. Sol has not been graded on those questions yet.

## Version 1.1 (October 2026)

This version keeps the same website and the same way of working. What changed:

- **A newer AI model.** Version 1.1 used OpenAI's Luna model (gpt-6-luna) in place of gpt-4.1. The page itself names no model.
- **One path for every message.** Small talk gets a short plain reply. A catalog question (for example, "Which studies have a 2026 season?") is answered at once from the saved catalog, with no database run.
- **No made-up numbers in results.** Results are worked out by code from the records the assistant fetched. The model's own notes are labelled unverified, and a note that holds a number nothing backs is left out of the answer; the Full report keeps it, marked.
- **Eleven new statistics.** Analysis of variance, genotype × environment, heritability, heterosis, correlations between entry means, stress indices, rankings, mean comparisons and more, each computed in plain Python from the fetched records, with p-values where they apply.
- **Zero values are kept.** The database's observations service leaves out values recorded as 0. The assistant now reads the plot records, so zeros count. Counts are shown first, with exact labels.

How well it answers: on 164 single-statistic questions against SweetPotatoBase, graded by code, Luna gives the right number in 82, a wrong number in 8, no number in 36 (asking a question back counts here), and stops without an answer in 38. In that run it showed no made-up number. (24 Oct 2026 run; the release check of 14 questions passed 14 of 14.)
