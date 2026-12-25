# Product Category Architecture Guardrails: Web Application / SaaS Portal (SPA / SSR / Dashboard)

- **Category ID**: `web-app`
- **Scope & Purpose**: Ứng dụng web người dùng, admin portal, SaaS dashboard với SEO hoặc trải nghiệm tương tác cao
- **Recommended Stacks**: `web`
- **Baseline Architecture Style**: `vertical-slice`

## 1. Core Engineering Contract
Phân chia rõ server vs client state; dùng server cache (TanStack Query) cho API data và store cục bộ (Zustand) cho UI state; tối ưu Core Web Vitals.

## 2. Operational & Lifecycle Checklist
- **Configuration & Secrets**: Load all runtime variables from validated environments; zero hardcoded credentials, static test tokens, or local LAN IPs.
- **Error Handling**: Follow strict domain error mapping (RFC 9457 for APIs, typed sealed errors for mobile/desktop, standard POSIX exit codes for CLI tools).
- **Resource Management**: Bounded cache sizes, graceful shutdown on termination signals, and automatic release of platform handles/descriptors.
- **Testing & Verification**: Pure unit tests using fast in-memory Fakes; integration tests against realistic platform runners.
