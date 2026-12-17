**English** · [Tiếng Việt](SECURITY.vi.md)

# Security policy

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

Report it privately through GitHub: **Security → Report a vulnerability** on this repository
(private vulnerability reporting). If that button is not available, contact the maintainers (`@the-daonm`, `@Yii-de`)
privately through the team chat.

Please include what is affected (module, endpoint or workflow), how to reproduce it, and the impact you expect.
We aim to acknowledge a report within 3 days and to agree on a fix and disclosure date with you.

## Scope

- The Python package (`src/meteo/`), the web API (`meteo.api`) and the GitHub Actions workflows.
- The project calls public, key-less APIs (Open-Meteo, NOAA). Never commit API keys, tokens or personal data;
  the CI hygiene check rejects files that look like secrets.
- Out of scope: the accuracy of weather forecasts (open a normal issue) and problems in third-party services.
