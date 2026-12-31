# Contributing

Thanks for helping. You don't need to write code to be useful here.

## Vets

Read [`api/advice.json`](api/advice.json) and open an issue with anything wrong, missing or unsafe. This is the most needed help right now.

## Farmers

Open an issue, in Tamil or English, and tell us what you check first when birds look sick, and what would make an app like this useful to you.

## Sharing photos

Open an issue before sending any. For each photo we need:

- Permission from the farm to publish it under an open license
- The label, and who gave it: a lab test, a vet, or a guess
- The farm's region and the date

Leave out people's faces, names and phone numbers, and the farm's exact location.

## Developers

1. Pick an issue and comment that you're taking it.
2. Fork the repo and create a branch.
3. Set it up as the README describes.
4. Run `pytest`.
5. Open a pull request that says what changed and why.

## Rules for changes

- Never word a result as a diagnosis. Say "possible signs of".
- Don't add medicine names or doses. That is the vet's call.
- Changes to advice text need a vet's review before merging.
- Changes to the model must include `metrics.json`, with the recall for each class.
- Don't commit datasets or model files.

Be kind and assume good intent.
