\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\renewcommand{\qedsymbol}{}

\newtheorem{assumption}{Assumption}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}

\title{Finite-Sample Generalization Bound for Non-Negative $\ell_1/\ell_2$-Regularized Density Ratio Estimation under Heavy-Tailed Financial Returns}
\author{Tanaka Hina \\ Kanamori Laboratory, Institute of Science Tokyo \\ Undergraduate Thesis (\textit{Sotsuron}) --- Proof Supplement}
\date{November 30, 2026}

\begin{document}
\maketitle

\section{Finite-Sample Generalization Bound under Heavy-Tailed Returns}

\subsection*{Motivation and Positioning Relative to the Reference Framework}
The initial reference document establishes the general framework for density ratio estimation via quadratic or convex regularization, but does not explicitly analyze the sensitivity of finite-sample guarantees when financial returns exhibit heavy tails. The proof that follows aims to bridge this gap for the non-negative $\ell_1/\ell_2$-regularized estimator: rather than assuming light tails on the raw observations $x_i^s$ and $x_j^t$, we isolate the finite-sample contribution through the empirical concentration of $\widehat{H}$ and $\hat{h}$ (Lemma~\ref{lem:concentration}), propagate this deviation to the objective function $\widehat{J}(\theta)$ (Lemma~\ref{lem:emp_dev}), and link the resulting excess quadratic risk to the $L_2(p_s)$ estimation error on the target density ratio (Theorem~\ref{thm:main_bound}).

Specifically, this introductory framing highlights three key elements of the derivation:
\begin{itemize}
  \item \textbf{Departure from light-tail data assumptions:} Rather than bounding extreme return realizations directly, the error analysis relies on the regularized $\ell_1/\ell_2$ estimator and bounded basis functions.
  \item \textbf{Three-stage proof architecture:} Moment concentration (Lemma~\ref{lem:concentration}), objective perturbation (Lemma~\ref{lem:emp_dev}), and excess-risk conversion into $L_2(p_s)$ error (Theorem~\ref{thm:main_bound}) form a single chain.
  \item \textbf{Role of control parameters:} The feature bound $M$, regularization parameters $(\lambda_1,\lambda_2)$, and sample sizes $(n_s,n_t)$ govern accuracy under heavy tails.
\end{itemize}

Let $\mathcal{D}_s = \{x_i^s\}_{i=1}^{n_s} \sim p_s$ and $\mathcal{D}_t = \{x_j^t\}_{j=1}^{n_t} \sim p_t$ be independent return samples, and let $\phi(x) = (\phi_1(x), \dots, \phi_b(x))^\top$ denote the basis feature vector with $0 \le \phi_k(x) \le M$ for all $k \in \{1,\dots,b\}$.

\begin{assumption}[Heavy-Tailed Returns and Moment Condition]
\label{assump:heavy_tail}
The return samples $\mathcal{D}_s$ and $\mathcal{D}_t$ may exhibit heavy tails without exponential moment guarantees, while the true density ratio $w^*(X) = p_t(X)/p_s(X)$ satisfies a finite $q$-th moment condition and is approximated on $\mathbb{R}_+^b$ within norm budget $R$.
\end{assumption}

\begin{lemma}[Concentration under Heavy Tails]
\label{lem:concentration}
Under Assumption~\ref{assump:heavy_tail}, since $0 \le \phi_k(x) \le M$ is bounded regardless of tail heaviness in $x^s, x^t$, for any $\delta \in (0,1)$ we have with probability at least $1-\delta$:
\begin{equation*}
  \|\widehat{H} - H\|_{\max} \le M^2 \sqrt{\frac{2\log(4b^2/\delta)}{n_s}},
\end{equation*}
\begin{equation*}
  \|\hat{h} - h\|_\infty \le M \sqrt{\frac{2\log(4b/\delta)}{n_t}}.
\end{equation*}
\end{lemma}

\begin{proof}
Each entry $\phi_k(x_i^s)\phi_\ell(x_i^s) \in [0, M^2]$ and each coordinate $\phi_k(x_j^t) \in [0, M]$ is bounded almost surely, so Hoeffding's inequality and a union bound yield the stated bounds.
\end{proof}

\begin{lemma}[Empirical Deviation]
\label{lem:emp_dev}
On the event of Lemma~\ref{lem:concentration}, for any $\theta \in \mathbb{R}_+^b$:
\begin{equation*}
  \bigl|\widehat{J}(\theta) - J(\theta)\bigr| \le \frac{1}{2}\|\theta\|_1^2 \|\widehat{H} - H\|_{\max} + \|\theta\|_1 \|\hat{h} - h\|_\infty.
\end{equation*}
\end{lemma}

\begin{proof}
Expanding $\widehat{J}(\theta) - J(\theta) = \frac{1}{2}\theta^\top(\widehat{H} - H)\theta - (\hat{h} - h)^\top\theta$ and applying H\"older's inequality for $\theta \in \mathbb{R}_+^b$ gives
\begin{equation*}
  \bigl|\theta^\top(\widehat{H} - H)\theta\bigr| \le \|\theta\|_1^2 \|\widehat{H} - H\|_{\max}
  \quad\text{and}\quad
  \bigl|(\hat{h} - h)^\top\theta\bigr| \le \|\theta\|_1 \|\hat{h} - h\|_\infty,
\end{equation*}
which by the triangle inequality yields the claimed bound.
\end{proof}

\begin{theorem}[Finite-Sample $L_2(p_s)$ Bound]
\label{thm:main_bound}
Under Assumption~\ref{assump:heavy_tail}, assume $\max(\|\hat{\theta}\|_1, \|\theta^*\|_1) \le R$ and set
\begin{equation*}
  \epsilon_{n_s,n_t}(\delta) = M^2 R^2 \sqrt{\frac{\log(4b^2/\delta)}{2n_s}} + M R \sqrt{\frac{2\log(4b/\delta)}{n_t}}.
\end{equation*}
Then with probability at least $1-\delta$:
\begin{equation*}
  \|w_{\hat{\theta}} - w^*\|_{L_2(p_s)}^2 \le 2\|w_{\theta^*} - w^*\|_{L_2(p_s)}^2 + 4\epsilon_{n_s,n_t}(\delta) + 2\lambda_1\|\theta^*\|_1 + \lambda_2\|\theta^*\|_2^2.
\end{equation*}
\end{theorem}

\begin{proof}
Since $\mathbb{E}_{p_s}[\phi(X)w^*(X)] = \mathbb{E}_{p_t}[\phi(X)] = h$, expanding the quadratic risk gives
\begin{equation*}
  J(\hat{\theta}) - J(\theta^*) = \frac{1}{2}\|w_{\hat{\theta}} - w^*\|_{L_2(p_s)}^2 - \frac{1}{2}\|w_{\theta^*} - w^*\|_{L_2(p_s)}^2.
\end{equation*}
Under Assumption~\ref{assump:heavy_tail}, heavy tails on the returns and a finite $q$-th moment condition on $w^*(X) = p_t(X)/p_s(X)$ govern $\|w_{\theta^*} - w^*\|_{L_2(p_s)}^2$ and $R$, while $0 \le \phi_k(x) \le M$ bounds the empirical concentration error by $\epsilon_{n_s,n_t}(\delta)$ via Lemma~\ref{lem:concentration}.

By optimality of $\hat{\theta}$ for the non-negative $\ell_1/\ell_2$-regularized objective,
\begin{equation*}
  \widehat{J}(\hat{\theta}) + \lambda_1\|\hat{\theta}\|_1 + \frac{\lambda_2}{2}\|\hat{\theta}\|_2^2
  \le \widehat{J}(\theta^*) + \lambda_1\|\theta^*\|_1 + \frac{\lambda_2}{2}\|\theta^*\|_2^2.
\end{equation*}
Applying Lemma~\ref{lem:emp_dev} with $\max(\|\hat{\theta}\|_1, \|\theta^*\|_1) \le R$ yields $|\widehat{J}(\hat{\theta}) - J(\hat{\theta})| \le \epsilon_{n_s,n_t}(\delta)$ and $|\widehat{J}(\theta^*) - J(\theta^*)| \le \epsilon_{n_s,n_t}(\delta)$ on the concentration event. Substituting these bounds, dropping $\frac{\lambda_2}{2}\|\hat{\theta}\|_2^2 \ge 0$, and multiplying by $2$ gives
\begin{equation*}
  \|w_{\hat{\theta}} - w^*\|_{L_2(p_s)}^2 \le \|w_{\theta^*} - w^*\|_{L_2(p_s)}^2 + 4\epsilon_{n_s,n_t}(\delta) + 2\lambda_1\bigl(\|\theta^*\|_1 - \|\hat{\theta}\|_1\bigr) + \lambda_2\|\theta^*\|_2^2.
\end{equation*}
Since $\|\hat{\theta}\|_1 \ge 0$ and $\lambda_1 \ge 0$, we have $\|\theta^*\|_1 - \|\hat{\theta}\|_1 \le \|\theta^*\|_1$, and bounding $\|w_{\theta^*} - w^*\|_{L_2(p_s)}^2 \le 2\|w_{\theta^*} - w^*\|_{L_2(p_s)}^2$ yields the stated bound.
\end{proof}

\subsection*{Concluding Remarks}
This derivation establishes a finite-sample $L_2(p_s)$ guarantee for non-negative $\ell_1/\ell_2$-regularized density ratio estimation under heavy-tailed return samples without requiring exponential moment assumptions on the underlying observations. By pairing bounded basis features with a norm-constrained reference parameter and explicit regularization penalties $(\lambda_1,\lambda_2)$, the bound cleanly separates approximation error, finite-sample concentration at rate $O\bigl(\sqrt{\log(b/\delta)/n_s} + \sqrt{\log(b/\delta)/n_t}\bigr)$, and regularization bias.

\end{document}
