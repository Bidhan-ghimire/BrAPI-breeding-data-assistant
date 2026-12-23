# Check a sweetpotato trial mean

Can you tell which observations went into the answer? Try the built-in question, then check the evidence behind it. You can also work through the [example by hand](#check-the-arithmetic-by-hand) without opening the app.

## Try the public example

Use only public information you can share. The demo sends messages and relevant data excerpts to OpenAI and saves run records on its server. A message can be processed before you approve a data request.

1. Open the [demo](https://huggingface.co/spaces/bidhanghimire/brapi-breeding-assistant). Under **Try a question**, select the first example and send it.

   > In study 05DISE178HFLNO7, what is the pooled mean of the variable 'Reaction to Fusarium Wilt estimating 0-5'?

2. Check the proposed study and trait. Choose **Approve** if they match. If they differ, ask for a correction or choose **Cancel**.
3. If a preview appears, open **Full report · sources & methods** and read **Data preview**. It shows a sample. Check that the right study and measurements are present before choosing **Continue to analysis**.
4. Compare the short answer with the report. Use **Copy complete report** to save a private copy before starting a new question.

## What to check

| Question | Where to look |
| --- | --- |
| How many values went into the mean? | Find the mean row in **Results at full precision**. Read **Sample** alongside **Value**. Chat may round the value. |
| Are these scores or physical measurements? | Check **Units and rating scales** for evidence of the 0–5 scale. Flag any conflicting or missing information. |
| Which values were left out? | Read **Data quality and exclusions** and **Statistical methods** when present. A plot count alone cannot tell you how many measurements are missing. |

If you have the full public records, match the study, variable and filters before calculating the mean. Check for repeat measurements on the same plot. A pooled mean weights each included observation equally, so a plot with two scores can contribute twice. The preview alone cannot verify the entire calculation.

## Check the arithmetic by hand

These four plots are invented. Each has room for one score.

| Plot | Score | Counted in the mean? |
| --- | --- | --- |
| A | 0 | Yes |
| B | 2 | Yes |
| C | 3 | Yes |
| D | Missing | No |

The three recorded scores give **(0 + 2 + 3) / 3 = 1.67** after rounding. Dropping the zero would give 2.50. Filling the missing score with zero would give 1.25. Those are useful checks if your count differs. A mean rating describes the recorded scores and does not establish which variety to advance.

## Tell us where you got stuck

[Share one observation on GitHub](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/issues/new?template=research_feedback.yml). A stopped attempt is useful too. For example, “I found the mean but couldn’t tell whether the same plot was scored twice.” If you were invited by email, you can reply there instead.

GitHub issues are public. Leave out private trial details, credentials, chat logs and full reports. If you suspect a calculation error, [report a bug](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/issues/new?template=bug_report.yml) with a small invented example.
