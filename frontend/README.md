# Quant-RAG web application

Independent Next.js, React and Tailwind application. Use Node.js 24 and `npm ci`,
then `npm run dev` to serve port 3000. `npm run build` creates the production build;
`npm start` serves it. Run `npm run lint`, `npm run typecheck`, and `npm test` before publishing.

Copy `.env.example` to `.env.local` and configure the Python service URL and token.
Only the Next.js server reads `API_BASE_URL` and `API_TOKEN`; never use a
`NEXT_PUBLIC_` variable for either credential. Production also requires
`FRONTEND_USERNAME` and a strong `FRONTEND_PASSWORD` of at least 16 characters.
HTTP Basic authentication protects both the UI and server routes. Use HTTPS.

The interface accepts questions and CSV/Excel uploads, displays numerical answers,
and hides generated Python under **View Code**. Files are limited to 4 MiB to fit
Vercel's function payload limit. All people with the workspace credentials share
the same uploaded datasets; this is a trusted workspace, not per-user storage.

When the backend's optional reviewer is on, the expandable **Reviewer Critique** audit lists each candidate's approval,
requested corrections, or review failure. Rejected code is rewritten before it
can execute; the successful result and its downloaded JSON retain the history.
Failed analyses can also show their review history. Findings are rendered as text.
AI review can miss quantitative errors and is not a guarantee of correctness.

For Vercel, choose **Root Directory = frontend**, the Next.js preset, Node.js 24,
`npm ci`, and `npm run build`. Configure the four server environment variables
for each deployment. Analysis/upload routes allow 300 seconds; use a plan with
that allowance. The Python backend responds by 240 seconds by default.

See [deployment instructions](../docs/deployment.md) for the Cloud Run execution
boundary, durable upload storage, authentication, and data preparation.
