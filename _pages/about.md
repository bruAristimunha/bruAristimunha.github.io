---
permalink: /
title: ""
excerpt: ""
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

{% include_relative includes/intro.md %}

<h2 id="-featured">Selected work</h2>

{% assign ubm = site.data.publications | where: "id", "paper-p42" | first %}
<section class="featured-paper featured-paper--ubm" aria-labelledby="universal-brain-model">
  <div class="featured-paper__body">
    <p class="featured-paper__eyebrow">Research highlight · Co-first author · {{ ubm.year }}</p>
    <h3 class="featured-paper__title" id="universal-brain-model">
      <span class="visually-hidden">{{ ubm.map.label }}</span>
      <img src="{{ '/assets/images/publications/universal-brain-model.svg' | relative_url }}" width="1000" height="687" alt="">
    </h3>
    <p class="featured-paper__summary">{{ ubm.summary }}</p>
    <p class="featured-paper__links">
      <a class="featured-paper__primary" href="{{ ubm.links.pdf }}">Paper</a>
      <a href="{{ ubm.links.code }}">Code</a>
      <a href="{{ ubm.links.site }}">Meta FAIR demo</a>
    </p>
  </div>
  <div class="featured-paper__figure">
    <video id="ubm-animation" controls muted loop playsinline preload="none" width="640" height="640"
      poster="{{ '/assets/videos/universal-brain-model-poster.webp' | relative_url }}"
      aria-label="Meta FAIR animation showing EEG, MEG, intracranial EEG, fMRI and fNIRS sensors forming around a head, then merging into one brain. Silent.">
      <source src="{{ '/assets/videos/universal-brain-model.mp4' | relative_url }}" type="video/mp4">
      <a href="{{ ubm.links.site }}">Watch the animation at Meta FAIR</a>
    </video>
  </div>
</section>
<script>
  (() => {
    const video = document.getElementById('ubm-animation');
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    if (motion.matches || !window.IntersectionObserver) return;
    let resume = true;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        if (resume) video.play().catch(() => { /* Native controls remain available. */ });
      } else {
        resume = !video.paused || !video.played.length;
        video.pause();
      }
    });
    observer.observe(video);
    motion.addEventListener('change', () => {
      observer.disconnect();
      video.pause();
    }, { once: true });
  })();
</script>

{% comment %}
<section class="featured-paper featured-paper--video" aria-labelledby="masking-highlight-title">
  <div class="featured-paper__body">
    <p class="featured-paper__eyebrow">EEG foundation models · 2026</p>
    <h3 class="featured-paper__title" id="masking-highlight-title">What masking geometry works best for EEG foundation models?</h3>
    <p class="featured-paper__authors">Pierre Guetschel, Bruno Aristimunha, Yassine El Ouahidi, Arnaud Delorme, Thomas Moreau, and Michael Tangermann</p>
    <p class="featured-paper__summary">Which parts of an EEG signal should a model learn to reconstruct? In a controlled comparison of 58 models across MAE and JEPA, spatiotemporal masks spanning 2 seconds and a 9 cm radius performed best for both approaches. The results suggest hiding neighbouring electrodes together while keeping masks short in time.</p>
    <p class="featured-paper__summary">Watch Pierre Guetschel’s two-minute explanation, with English captions.</p>
    <p class="featured-paper__links">
      <a class="featured-paper__primary" href="https://arxiv.org/abs/2609.33487">Read the paper</a>
      <a href="https://pierregtch.github.io/eeg-fm-masking/">Project page</a>
      <a href="https://lnkd.in/p/eEjsJ9NA">Original video on LinkedIn</a>
    </p>
  </div>
  <div class="featured-paper__figure">
    <video controls playsinline preload="none" width="720" height="900"
      poster="{{ '/assets/videos/eeg-fm-masking-poster.jpg' | relative_url }}"
      aria-label="Pierre Guetschel explains masking geometry for EEG foundation models">
      <source src="{{ '/assets/videos/eeg-fm-masking.mp4' | relative_url }}" type="video/mp4">
      <track kind="captions" src="{{ '/assets/videos/eeg-fm-masking.en.vtt' | relative_url }}" srclang="en" label="English" default>
      <a href="{{ '/assets/videos/eeg-fm-masking.mp4' | relative_url }}">Download the video</a>.
    </video>
  </div>
</section>

<section class="featured-paper">
  <a
    class="featured-paper__figure"
    href="https://neural-interfaces26.github.io/"
    target="_blank"
    rel="noopener noreferrer"
  >
    <img
      src="{{ '/assets/images/publications/eeg-emg-foundation-challenge-2026.jpg' | relative_url }}"
      alt="EEG/EMG Foundation Challenge 2026 — 4 tracks, 4 generalization shifts: EEG-to-IMG (cross-stimulus), BCI decoding (cross-session), sleep onset (cross-user), EMG-to-Pose (cross-user)"
      width="1240" height="648"
      loading="lazy"
    >
  </a>
  <div class="featured-paper__body">
    <p class="featured-paper__eyebrow">Competition · Brain and Body Workshop at NeurIPS 2026</p>
    <h3 class="featured-paper__title">EEG/EMG Foundation Challenge 2026</h3>
    <p class="featured-paper__authors">Main lead: Bruno Aristimunha · Hosted by Inria and UC San Diego, with 30 organizers from 15 institutions and 8 countries</p>
    <p class="featured-paper__summary">I am the main lead of the 2026 competition. Four decoding tracks — EEG-to-Image, BCI decoding, sleep onset, and EMG-to-Pose — test models across new stimuli, sessions, and people. Registration is open; the competition runs 21 Sep – 21 Nov 2026, with a $20,000 prize pool and winners celebrated at NeurIPS in Sydney. The 2025 edition gathered 1,197 teams from 247 institutions.</p>
    <p class="featured-paper__links">
      <a href="https://neural-interfaces26.github.io/" target="_blank" rel="noopener noreferrer">Competition website</a>
      <a href="https://neural-interfaces26.github.io/tracks.html" target="_blank" rel="noopener noreferrer">Tracks</a>
      <a href="https://neural-interfaces26.github.io/register.html" target="_blank" rel="noopener noreferrer">Register</a>
    </p>
  </div>
</section>
{% endcomment %}

<section class="featured-paper">
  <a
    class="featured-paper__figure"
    href="{{ '/assets/pdfs/learning-aligned-eeg-representations.pdf' | relative_url }}"
    target="_blank"
    rel="noopener noreferrer"
  >
    <img
      src="{{ '/assets/images/publications/learning-aligned-eeg-representations.png' | relative_url }}"
      alt="Figure from Learning aligned EEG representations with subject-specific encoders"
      width="2000" height="1725"
      loading="lazy"
    >
  </a>
  <div class="featured-paper__body">
    <p class="featured-paper__eyebrow">EEG representation learning · Scientific Reports · 2026</p>
    <h3 class="featured-paper__title">Learning aligned EEG representations with subject-specific encoders</h3>
    <p class="featured-paper__authors">Bruna J. Lopes, Gabriel Schwartz, Sylvain Chevallier, Raphael Y. de Camargo, and Bruno Aristimunha</p>
    <p class="featured-paper__summary">Subject-specific encoders can internalise part of the alignment role usually handled by Euclidean Alignment. Cross-subject decoding performance holds, and head selection becomes the main remaining bottleneck.</p>
    <p class="featured-paper__links">
      <a href="https://www.nature.com/articles/s41598-026-69220-z" target="_blank" rel="noopener noreferrer">Read in Scientific Reports</a>
      <a href="{{ '/assets/pdfs/learning-aligned-eeg-representations.pdf' | relative_url }}" target="_blank" rel="noopener noreferrer">Read PDF</a>
      <a href="{{ '/assets/images/publications/learning-aligned-eeg-representations.png' | relative_url }}" target="_blank" rel="noopener noreferrer">Open figure</a>
    </p>
  </div>
</section>

<h2 id="journey">Journey</h2>

<div class="journey" data-journey>
  <div class="journey__header">
    <h3 class="journey__title">A research scientist, in motion</h3>
    <p class="journey__lede">
      Three countries, one through-line: building tools to decode signals from the brain. It started at a 2012 high-school science fair in Mato Grosso do Sul (I was sixteen), went through a cotutelle PhD between Paris-Saclay and UFABC, and continues today as a Research Associate at UC San Diego INC.
    </p>
  </div>

  <div class="journey__rail" role="tablist" aria-label="Career stages">
    <button type="button" role="tab" id="journey-tab-now" aria-controls="journey-panel-now" class="journey__rail-tab is-active" aria-selected="true" tabindex="0" data-journey-tab="now">
      <span class="journey__rail-kicker">Now</span>
      <span class="journey__rail-period">2026 →</span>
    </button>
    <button type="button" role="tab" id="journey-tab-before" aria-controls="journey-panel-before" class="journey__rail-tab" aria-selected="false" tabindex="-1" data-journey-tab="before">
      <span class="journey__rail-kicker">PhD</span>
      <span class="journey__rail-period">2020 — 2026</span>
    </button>
    <button type="button" role="tab" id="journey-tab-origin" aria-controls="journey-panel-origin" class="journey__rail-tab" aria-selected="false" tabindex="-1" data-journey-tab="origin">
      <span class="journey__rail-kicker">Early years</span>
      <span class="journey__rail-period">2012 — 2020</span>
    </button>
  </div>

  <div class="journey__panels">
    <section class="journey__panel is-active" id="journey-panel-now" aria-labelledby="journey-tab-now" tabindex="0" data-journey-panel="now" role="tabpanel" aria-hidden="false">
      <header class="journey__panel-head">
        <div class="journey__panel-kicker">Act 01 — Now</div>
        <div class="journey__panel-period">2026 →</div>
        <h3 class="journey__panel-title">Research Scientist</h3>
        <div class="journey__panel-place">UC San Diego INC 🇺🇸</div>
        <p class="journey__panel-summary">Research Associate at UC San Diego (INC). Lead maintainer of <strong>Braindecode</strong> and <strong>MOABB</strong>. Lead organizer of the MLSP 2025 Special Session on Decoding the Brain Time Series.</p>
      </header>
      <ol class="journey__milestones">
        <li class="journey__ms is-highlight">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2025</span>
            <span class="journey__ms-label">NeurIPS 2025 Competition — EEG Foundation Challenge</span>
          </div>
          <div class="journey__ms-note">Led the organization of <em>From Cross-Task to Cross-Subject EEG Decoding</em>, with Terrence J. Sejnowski, Isabelle Guyon, Alan Evans, Scott Makeig, Arnaud Delorme and Alexandre Gramfort.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2025</span>
            <span class="journey__ms-label">MLSP 2025 Special Session</span>
          </div>
          <div class="journey__ms-note">Lead organizer of Decoding the Brain Time Series at IEEE MLSP.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2026 →</span>
            <span class="journey__ms-label">UC San Diego INC</span>
          </div>
          <div class="journey__ms-note">Research Associate at the Institute for Neural Computation.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023 →</span>
            <span class="journey__ms-label">Reviewer for ML/neuro venues</span>
          </div>
          <div class="journey__ms-note">NeurIPS (×2), ICLR, ICML, JMLR, NeuroImage, Imaging Neuroscience, PeerJ CS, L4DC@ICLR.</div>
        </li>
      </ol>
    </section>

    <section class="journey__panel journey__panel--wide" id="journey-panel-before" aria-labelledby="journey-tab-before" tabindex="0" data-journey-panel="before" role="tabpanel" aria-hidden="true">
      <header class="journey__panel-head">
        <div class="journey__panel-kicker">Act 02 — Before</div>
        <div class="journey__panel-period">2020 — 2026</div>
        <h3 class="journey__panel-title">PhD in Computer Science (cotutelle)</h3>
        <div class="journey__panel-place">Université Paris-Saclay 🇫🇷 · UFABC 🇧🇷</div>
        <p class="journey__panel-summary">Cotutelle PhD: <em>Learning Representations of Electroencephalogram using Deep Learning</em> (Paris-Saclay) / <em>Aprendizado de Representações para Eletroencefalografia usando Aprendizado Profundo</em> (UFABC). Advisors: Sylvain Chevallier, Marie-Constance Corsi, Raphael Y. de Camargo. Sandwich period at King's College London with Walter H. L. Pinaya. Funded by INRIA (FR) and CAPES (BR).</p>
      </header>
      <ol class="journey__milestones">
        <li class="journey__ms is-highlight">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2026</span>
            <span class="journey__ms-label">PhD defense</span>
          </div>
          <div class="journey__ms-note">Cotutelle thesis defended February 2026 at Paris-Saclay & UFABC.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2024</span>
            <span class="journey__ms-label">Geometric Neural Network (JNE)</span>
          </div>
          <div class="journey__ms-note">Phase-space SPDNet for BCI-EEG decoding, in the <em>Journal of Neural Engineering</em> with Carrara, Corsi, Papadopoulo.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2024</span>
            <span class="journey__ms-label">MOABB benchmark study</span>
          </div>
          <div class="journey__ms-note">Largest EEG-based BCI reproducibility study for open science. With Chevallier, Carrara, Guetschel, et al.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2024</span>
            <span class="journey__ms-label">Euclidean alignment (JNE)</span>
          </div>
          <div class="journey__ms-note">Systematic evaluation of Euclidean alignment with deep learning for EEG decoding. Junqueira, Aristimunha, Chevallier, de Camargo.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2024</span>
            <span class="journey__ms-label">Alljoined dataset (CVPR-W)</span>
          </div>
          <div class="journey__ms-note">EEG-to-Image decoding dataset, CVPR 2024 Workshop on Data Curation in Medical Imaging.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2024</span>
            <span class="journey__ms-label">MOABB Zenodo release</span>
          </div>
          <div class="journey__ms-note">Mother of all BCI Benchmarks: software registry at INRIA, DOI 10.5281/zenodo.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">Synthetic Sleep EEG (NeurIPS DGM4H)</span>
          </div>
          <div class="journey__ms-note">Latent diffusion models for EEG generation, NeurIPS 2023 DGM4H Workshop (Spotlight).</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">Sleep-Energy (IEEE Access)</span>
          </div>
          <div class="journey__ms-note">Energy optimization for sleep stage scoring. With Bayerlein, Cardoso, Pinaya, de Camargo.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">IVA for Motor Imagery (ICASSP)</span>
          </div>
          <div class="journey__ms-note">Independent Vector Analysis on EEG-Based Motor Imagery Classification, ICASSP 2023.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">Braindecode registered</span>
          </div>
          <div class="journey__ms-note">Software registration with INRIA, V1.0 (01/08/2023).</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">Braindecode Code-Sprint</span>
          </div>
          <div class="journey__ms-note">Organized the European 2023 sprint.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">King's College London (sandwich)</span>
          </div>
          <div class="journey__ms-note">Visiting period under Walter H. L. Pinaya.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2023</span>
            <span class="journey__ms-label">Started Paris-Saclay leg</span>
          </div>
          <div class="journey__ms-note">Cotutelle PhD enrollment at Paris-Saclay (in addition to UFABC). INRIA scholarship.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2022</span>
            <span class="journey__ms-label">Glasgow / FGV intern</span>
          </div>
          <div class="journey__ms-note">Data Scientist intern at the University of Glasgow & Fundação Getúlio Vargas.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2021</span>
            <span class="journey__ms-label">FGV consultant</span>
          </div>
          <div class="journey__ms-note">Data Science consultant on an IDB-funded urban-data project (Waze car-accident detection in São Paulo). Stack: AWS, SQL, Python, Dash.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2020</span>
            <span class="journey__ms-label">PhD start (UFABC)</span>
          </div>
          <div class="journey__ms-note">Began PhD in Computer Science at UFABC under Raphael Y. de Camargo. CAPES scholarship.</div>
        </li>
      </ol>
    </section>

    <section class="journey__panel" id="journey-panel-origin" aria-labelledby="journey-tab-origin" tabindex="0" data-journey-panel="origin" role="tabpanel" aria-hidden="true">
      <header class="journey__panel-head">
        <div class="journey__panel-kicker">Act 03 — Origin</div>
        <div class="journey__panel-period">2012 — 2020</div>
        <h3 class="journey__panel-title">From science fairs to undergrad</h3>
        <div class="journey__panel-place">IFMS · UCDB · UFMS · UFABC 🇧🇷</div>
        <p class="journey__panel-summary">The spark: a 2012 high-school science fair in Mato Grosso do Sul. From a Junior Scientific Initiation scholarship at IFMS, to a computer-vision internship at UCDB INOVISÃO lab, to two undergrad degrees at UFABC, with prizes and first-author papers along the way.</p>
      </header>
      <ol class="journey__milestones">
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2020</span>
            <span class="journey__ms-label">Double BSc graduation</span>
          </div>
          <div class="journey__ms-note">UFABC: BSc in Science & Technology (with parallel work toward Computer Science). 2nd best undergrad paper at ERAMIA-SP 2020.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2018</span>
            <span class="journey__ms-label">Scientific Initiation — Neuroscience</span>
          </div>
          <div class="journey__ms-note">CNPq fellow: functional brain connectivity via causality in time series. UFABC.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2016</span>
            <span class="journey__ms-label">Entered UFABC</span>
          </div>
          <div class="journey__ms-note">Bacharelado Interdisciplinar em Ciência e Tecnologia. Transferred from UFMS.</div>
        </li>
        <li class="journey__ms is-highlight">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2015</span>
            <span class="journey__ms-label">First conference papers</span>
          </div>
          <div class="journey__ms-note">Sibgrapi 2015 + Computer on the Beach: computer-vision work on bamboo-borer (<em>Dinoderus minutus</em>) detection from the UCDB INOVISÃO lab.</div>
        </li>
        <li class="journey__ms is-highlight">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2014</span>
            <span class="journey__ms-label">UCDB Computer Vision intern</span>
          </div>
          <div class="journey__ms-note">INOVISÃO lab under Prof. Hemerson Pistori: animal-behavior extraction from images. While still in high school.</div>
        </li>
        <li class="journey__ms">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2014</span>
            <span class="journey__ms-label"><span class="egg" tabindex="0">FEBRACE<span class="egg__pop"><img src="{{ '/assets/images/febrace-throwback.jpg' | relative_url }}" alt="A teenage Bruno presenting his BIO 240 project at the FEBRACE booth" loading="lazy"><span class="egg__cap">young me, defending BIO 240 at FEBRACE 🔬</span></span></span> + ABRITEC + ABRIC awards</span>
          </div>
          <div class="journey__ms-note">4th place Biological Sciences (FEBRACE national fair); ABRITEC Distinction in Science Incentive; ABRIC Excellence in Scientific Initiation. For the Wi-Fi pest-repellence project.</div>
        </li>
        <li class="journey__ms is-highlight">
          <span class="journey__ms-dot" aria-hidden="true"></span>
          <div class="journey__ms-row">
            <span class="journey__ms-year">2012</span>
            <span class="journey__ms-label">First science fair (IFMS)</span>
          </div>
          <div class="journey__ms-note">SESC Prize at FETEC/MS. The very first project: photography use among IFMS high-school students.</div>
        </li>
      </ol>
    </section>
  </div>
</div>

<h2 id="-research-overview">Research overview</h2>

{% include research_map.html %}

<p class="research-map__actions">
  <a
    class="research-map__action-link"
    href="{{ '/research-overview-figure.html' | relative_url }}"
    target="_blank"
    rel="noopener noreferrer"
  >
    Open standalone figure
  </a>
</p>


<header class="publication-heading">
<h2 id="-publications-full-list">Publications</h2>
<p class="publication-profiles"><a href="https://scholar.google.com/citations?user=2Gd5gOQAAAAJ">Google Scholar</a><a href="https://orcid.org/0000-0001-5258-2995">ORCID</a><a href="https://openalex.org/A5060466816">OpenAlex</a></p>
</header>

{% assign pubs = site.data.publications %}
{% assign n_journal = pubs | where: "type", "journal" | size %}
{% assign n_conference = pubs | where: "type", "conference" | size %}
{% assign n_workshop = pubs | where: "type", "workshop" | size %}
{% assign n_abstract = pubs | where: "type", "abstract" | size %}
{% assign n_software = pubs | where: "type", "software" | size %}
{% assign n_report = pubs | where: "type", "report" | size %}
{% assign n_all = pubs | size %}
{% assign preprint_statuses = "submitted,under-review" | split: "," %}
{% assign year_groups = pubs | group_by: "year" | sort: "name" | reverse %}
{% assign chart_groups = pubs | group_by: "year" | sort: "name" %}
<div class="pubtrack" data-pubtrack>
<div class="pubtrack__overview">
<div class="pubtrack__chart-wrap">
<h3 class="pubtrack__chart-title">Publications by year</h3>
<nav class="pubtrack__chart" aria-label="Publications by year">
{% assign first_year = chart_groups | first %}
{% assign last_year = chart_groups | last %}
{% assign chart_start = first_year.name | plus: 0 %}
{% assign chart_end = last_year.name | plus: 0 %}
{% for y in (chart_start..chart_end) %}
{% assign ystr = y | append: "" %}
{% assign g = chart_groups | where: "name", ystr | first %}
{% if g %}
<a class="pubtrack__col" href="#pubyear-{{ y }}" data-chart-year="{{ y }}" aria-label="{{ g.items | size }} publication{% if g.items.size != 1 %}s{% endif %} in {{ y }}">
<span class="pubtrack__stack">{% for pub in g.items %}<i class="pubtrack__cell pubtrack__cell--{{ pub.type }}" data-cell-type="{{ pub.type }}" title="{{ pub.title | escape }}"></i>{% endfor %}</span>
<span class="pubtrack__col-year"><span class="pubtrack__century">{{ ystr | slice: 0, 2 }}</span>{{ ystr | slice: 2, 2 }}</span>
</a>
{% else %}
<span class="pubtrack__col pubtrack__col--empty" aria-hidden="true">
<span class="pubtrack__stack"><i class="pubtrack__tick"></i></span>
<span class="pubtrack__col-year"><span class="pubtrack__century">{{ ystr | slice: 0, 2 }}</span>{{ ystr | slice: 2, 2 }}</span>
</span>
{% endif %}
{% endfor %}
</nav>
<p class="pubtrack__chart-note">One square per work. Select a year to browse. Conferences use the event year.</p>
</div>
{% include citation-growth.html %}
</div>
<div class="pubtrack__filters" role="group" aria-label="Filter publications by type">
<button type="button" class="pubtrack__filter is-active" data-filter="all" aria-pressed="true">All <span class="pubtrack__count">{{ n_all }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--journal" data-filter="journal" aria-pressed="false">Journal <span class="pubtrack__count">{{ n_journal }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--conference" data-filter="conference" aria-pressed="false">Conference <span class="pubtrack__count">{{ n_conference }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--workshop" data-filter="workshop" aria-pressed="false">Workshop <span class="pubtrack__count">{{ n_workshop }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--abstract" data-filter="abstract" aria-pressed="false">Abstract <span class="pubtrack__count">{{ n_abstract }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--software" data-filter="software" aria-pressed="false">Software <span class="pubtrack__count">{{ n_software }}</span></button>
<button type="button" class="pubtrack__filter pubtrack__filter--report" data-filter="report" aria-pressed="false">Report <span class="pubtrack__count">{{ n_report }}</span></button>
</div>
<div class="visually-hidden" role="status" data-pub-status></div>
<noscript><a href="{{ '/publications.bib' | relative_url }}">Download the bibliography (BibTeX)</a></noscript>
<label class="pubtrack__manual" hidden>Copy the selected citation text<textarea readonly rows="4"></textarea></label>
<div class="pubtrack__years">
{% for group in year_groups %}
<div class="pubtrack__year anchor" id="pubyear-{{ group.name }}" data-year-group>
<div class="pubtrack__year-head">
<h3 class="pubtrack__year-label">{{ group.name }}</h3>
<span class="pubtrack__note-heading" aria-hidden="true">Takeaways</span>
</div>
<div class="pubtrack__rows">
{% assign dated_pubs = group.items | where_exp: "p", "p.event_month != nil" | sort: "event_month" | reverse %}
{% assign undated_pubs = group.items | where_exp: "p", "p.event_month == nil" | sort: "venue" %}
{% assign last_pubs = group.items | where: "last_in_year", true %}
{% assign ordered_pubs = dated_pubs | concat: undated_pubs | where_exp: "p", "p.last_in_year != true" | concat: last_pubs %}
{% for pub in ordered_pubs %}
{% assign authors = pub.authors | escape | replace: "Aristimunha, B.", "<strong>Aristimunha, B.</strong>" | replace: "Pinto, B. A.", "<strong>Pinto, B. A.</strong>" %}
{% if pub.links.pdf %}{% assign title_href = pub.links.pdf | relative_url %}{% elsif pub.links.arxiv %}{% assign title_href = pub.links.arxiv %}{% elsif pub.links.doi %}{% assign title_href = pub.links.doi %}{% elsif pub.links.site %}{% assign title_href = pub.links.site %}{% else %}{% assign title_href = "" %}{% endif %}
<article class="pubtrack__entry pubtrack__entry--{{ pub.type }} anchor" id="{{ pub.id }}" data-type="{{ pub.type }}">
<div class="pubtrack__citation">
<h4 class="pubtrack__title">{% if title_href != "" %}<a href="{{ title_href | escape }}">{{ pub.title | escape }}</a>{% else %}{{ pub.title | escape }}{% endif %}</h4>
<p class="pubtrack__authors">{{ authors }}</p>
<p class="pubtrack__meta"><span class="pubtrack__type pubtrack__type--{{ pub.type }}">{{ pub.type | capitalize }}</span><span class="pubtrack__venue">{{ pub.venue }}</span>{% if pub.status %}<span class="pubtrack__status">{{ pub.status | replace: "-", " " }}</span>{% endif %}<span class="pubtrack__num">P{{ pub.num }}</span></p>
</div>
<p class="pubtrack__summary">{{ pub.summary | escape }}</p>
{% assign reference_url = pub.links.doi | default: pub.links.arxiv | default: pub.links.site | default: pub.links.journal %}
{% if reference_url == nil and pub.links.pdf %}{% assign reference_url = pub.links.pdf | absolute_url %}{% endif %}
{% assign reference_venue = pub.venue %}
{% if pub.citation_venue %}
{% assign reference_venue = pub.citation_venue %}
{% elsif pub.links.arxiv and preprint_statuses contains pub.status %}
{% assign reference_venue = "arXiv preprint" %}
{% elsif pub.status and pub.status != "demo" %}
{% capture reference_venue %}{{ pub.venue }} ({{ pub.status | replace: "-", " " }}){% endcapture %}
{% endif %}
{% assign title_end = pub.title | slice: -1, 1 %}
{% capture reference %}{{ pub.authors | remove: "*" }} ({{ pub.citation_year | default: pub.year }}). {{ pub.title }}{% unless ".?!" contains title_end %}.{% endunless %} {{ reference_venue }}.{% if reference_url %} {{ reference_url }}{% endif %}{% endcapture %}
<div class="pubtrack__links">
{% if pub.links.pdf %}<a href="{{ pub.links.pdf | relative_url }}">PDF</a>{% endif %}
{% if pub.links.arxiv %}<a href="{{ pub.links.arxiv }}">arXiv</a>{% endif %}
{% if pub.links.doi %}<a href="{{ pub.links.doi }}">DOI</a>{% endif %}
{% if pub.links.journal %}<a href="{{ pub.links.journal }}">Journal</a>{% endif %}
{% if pub.links.site %}<a href="{{ pub.links.site }}">Website</a>{% endif %}
{% if pub.links.code %}<a href="{{ pub.links.code }}">Code</a>{% endif %}
<span class="pubtrack__copies">
<button type="button" class="pubtrack__copy" data-copy-reference="{{ reference | escape }}" aria-label="Copy reference for {{ pub.title | escape }}"><span>Copy reference</span></button>
{% if pub.bibtex %}<button type="button" class="pubtrack__copy" data-copy-bibtex="{{ pub.bibtex | escape }}" aria-label="Copy BibTeX for {{ pub.title | escape }}"><span>Copy BibTeX</span></button>{% endif %}
</span>
{% if pub.figure or pub.abstract %}<details class="pubpanel pubpanel--{{ pub.type }}">
<summary class="pubpanel__toggle">{% if pub.figure and pub.abstract %}Abstract and figure{% elsif pub.abstract %}Abstract{% else %}Figure{% endif %}</summary>
<div class="pubpanel__body{% if pub.figure and pub.abstract %} pubpanel__body--split{% endif %}">
{% if pub.figure %}<a class="pubpanel__figure" href="{{ pub.figure | relative_url }}" target="_blank" rel="noopener noreferrer" title="Open figure at full size"><img src="{{ pub.figure | relative_url }}" alt="{% if pub.figure_alt %}{{ pub.figure_alt | escape }}{% else %}Summary figure for {{ pub.title | escape }}{% endif %}" loading="lazy"></a>{% endif %}
{% if pub.abstract %}<p class="pubpanel__abstract">{{ pub.abstract }}</p>{% endif %}
</div>
</details>{% endif %}
</div>
</article>
{% endfor %}
</div>
</div>
{% endfor %}
</div>
</div>


<h2 id="-education">Education</h2>

<div class="timeline-island">
  <ol class="timeline-island__list">
    <li class="timeline-island__item timeline-island__item--highlight">
      <div class="timeline-island__row">
        <span class="timeline-island__date">09/2020 – 02/2026</span>
        <span class="timeline-island__title">PhD in Computer Science</span>
      </div>
      <p class="timeline-island__detail">Cotutelle between <a href="https://www.universite-paris-saclay.fr/">Université Paris-Saclay</a> 🇫🇷 and <a href="https://www.ufabc.edu.br/">UFABC</a> 🇧🇷. Advised by <a href="https://sylvchev.github.io/">Sylvain Chevallier</a>, <a href="https://marieconstance-corsi.netlify.app/">Marie-Constance Corsi</a>, and <a href="https://rycamargo.github.io">Raphael Y. de Camargo</a>. Thesis: <a href="https://theses.fr/2026UPASG016"><em>Learning Representations of Electroencephalogram using Deep Learning</em></a>.</p>
    </li>
    <li class="timeline-island__item">
      <div class="timeline-island__row">
        <span class="timeline-island__date">2016 – 2020</span>
        <span class="timeline-island__title">Double BSc in Computer Science &amp; Science and Technology</span>
      </div>
      <p class="timeline-island__detail">Center for Mathematics, Computing, and Cognition, Federal University of ABC (UFABC), Brazil 🇧🇷.</p>
    </li>
  </ol>
</div>

<!-- # 💬 Invited Talks
- Fill with all the talks... -->

<h2 id="-work-experience">Work experience</h2>

<div class="timeline-island">
  <ol class="timeline-island__list">
    <li class="timeline-island__item timeline-island__item--highlight">
      <div class="timeline-island__row">
        <span class="timeline-island__date">2026 →</span>
        <span class="timeline-island__title">Research Associate, <a href="https://inc.ucsd.edu/people/#Associate-Members">UC San Diego (INC)</a></span>
      </div>
      <p class="timeline-island__detail">Institute for Neural Computation, USA 🇺🇸.</p>
    </li>
    <li class="timeline-island__item">
      <div class="timeline-island__row">
        <span class="timeline-island__date">03/2022 – 06/2022</span>
        <span class="timeline-island__title">Data Scientist Intern, University of Glasgow / FGV</span>
      </div>
      <p class="timeline-island__detail">United Kingdom 🇬🇧.</p>
    </li>
    <li class="timeline-island__item">
      <div class="timeline-island__row">
        <span class="timeline-island__date">03/2021 – 08/2021</span>
        <span class="timeline-island__title">Data Scientist Intern, Getúlio Vargas Foundation (FGV)</span>
      </div>
      <p class="timeline-island__detail">Brazil 🇧🇷.</p>
    </li>
    <li class="timeline-island__item">
      <div class="timeline-island__row">
        <span class="timeline-island__date">07/2014 – 12/2015</span>
        <span class="timeline-island__title">Research Intern (Computer Vision), Dom Bosco Catholic University</span>
      </div>
      <p class="timeline-island__detail">Brazil 🇧🇷. INOVISÃO lab during high school. I published two papers :)</p>
    </li>
  </ol>
</div>

<h2 id="-mentorship">Mentorship</h2>

Students and researchers I supervise or have mentored.

<h3 id="current-students">Current students and mentees</h3>

<ul class="mentorship" aria-labelledby="current-students">
  <li class="mentorship__card">
    <img class="mentorship__photo mentorship__photo--adam" src="{{ '/assets/images/mentorship/adam-mounir.jpg' | relative_url }}" alt="Adam Mounir" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name">Adam Mounir</h4>
    <span class="mentorship__role">Master intern</span>
    <p class="mentorship__detail">Université Paris-Saclay (Inria TAU), research internship on Braindecode.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/kuntal-kokate.jpg' | relative_url }}" alt="Kuntal Kokate" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/kuntal-kokate-b05743169">Kuntal Kokate</a></h4>
    <span class="mentorship__role">Master student</span>
    <p class="mentorship__detail">UC San Diego, MS in Machine Learning &amp; Data Science (ECE).</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/jose-mauricio.jpg' | relative_url }}" alt="Jose Mauricio" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/jos%C3%A9-maur%C3%ADcio-nunes-de-oliveira-junior-aa174b92/">Jose Mauricio</a></h4>
    <span class="mentorship__role">Master student</span>
    <p class="mentorship__detail">Federal University of ABC, Computer Science.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/bruna-junqueira.jpg' | relative_url }}" alt="Bruna Junqueira" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/brunajaflopes/">Bruna Junqueira</a></h4>
    <span class="mentorship__role">Undergrad → Master → PhD</span>
    <p class="mentorship__detail">USP, then the Mathématiques, Vision, Apprentissage master at Université Paris-Saclay; now my PhD student.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/kuber-shahi.jpg' | relative_url }}" alt="Kuber Shahi" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/kubershahi/">Kuber Shahi</a></h4>
    <span class="mentorship__role">Research mentee</span>
    <p class="mentorship__detail">UC San Diego.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/bhargav-kowshik.jpg' | relative_url }}" alt="Bhargav Kowshik" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/bkowshik/">Bhargav Kowshik</a></h4>
    <span class="mentorship__role">Research mentee</span>
    <p class="mentorship__detail">UC San Diego.</p>
  </li>
</ul>

<h3 id="mentorship-alumni">Alumni</h3>

<ul class="mentorship" aria-labelledby="mentorship-alumni">
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/leo-burgund.jpg' | relative_url }}" alt="Léo Burgund" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/leoburgund/">Léo Burgund</a></h4>
    <span class="mentorship__role">Master student → Yneuro</span>
    <p class="mentorship__detail">Université Paris-Saclay (M2 Mathematics &amp; AI), now Machine Learning Researcher at Yneuro.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo mentorship__photo--tom" src="{{ '/assets/images/mentorship/tom-mariani.jpg' | relative_url }}" alt="Tom Mariani" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/mariani-tom/">Tom Mariani</a></h4>
    <span class="mentorship__role">Master student → Yneuro</span>
    <p class="mentorship__detail">MVA, ENS Paris-Saclay / Mines, now Research Scientist at Yneuro.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/aman-jaiswal.jpg' | relative_url }}" alt="Aman Jaiswal" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/amanjaiswal1503/">Aman Jaiswal</a></h4>
    <span class="mentorship__role">Master student</span>
    <p class="mentorship__detail">UC San Diego, MS in Computer Science.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/taha-habib.jpg' | relative_url }}" alt="Taha Habib" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/taha-habib-a694a31b7/">Taha Habib</a></h4>
    <span class="mentorship__role">Undergrad → Master</span>
    <p class="mentorship__detail">Université Paris-Saclay, now a master student.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/gustavo-rodrigues.jpg' | relative_url }}" alt="Gustavo H. Rodrigues" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://orcid.org/0000-0002-0922-126X">Gustavo H. Rodrigues</a></h4>
    <span class="mentorship__role">Undergrad → Master</span>
    <p class="mentorship__detail">Universidade de São Paulo (USP), now a master student at USP.</p>
  </li>
  <li class="mentorship__card">
    <img class="mentorship__photo" src="{{ '/assets/images/mentorship/alexandre-janoni.jpg' | relative_url }}" alt="Alexandre Janoni" width="72" height="72" loading="lazy">
    <h4 class="mentorship__name"><a href="https://www.linkedin.com/in/alexandre-janoni-bayerlein-047955220/">Alexandre Janoni</a></h4>
    <span class="mentorship__role">Undergrad → Industry</span>
    <p class="mentorship__detail">Federal University of ABC, now at Hospital Albert Einstein.</p>
  </li>
</ul>

<h2 id="community">Community</h2>

During my PhD, I collaborated with research groups across the US (San Diego, San Francisco, Washington), UK, Ireland, Germany, Italy, Netherlands, Canada (Waterloo, MILA), Brazil (Sao Paulo), and France. Those collaborations turned into more than 16 publications (full/short papers, reports, abstracts), all listed on [Google Scholar](https://scholar.google.com.br/citations?user=2Gd5gOQAAAAJ). I particularly enjoyed the self-contained, code-oriented projects 🧠⚙️. For academic cooperation, contact me via email or [LinkedIn](https://www.linkedin.com/in/bruaristimunha/).

I organized the [Braindecode Code-Sprint](https://braindecode.org/sprint2023/) in the European summer of 2023, co-organized the workshop Designing Brain-Computer Interfaces from Theory to Real-Life Scenarios at the [Graz BCI 2024](https://github.com/Inria-NERV/Graz24-DesigningBCITools-Workshop) conference, led the [Special Session on Decoding the Brain Time Series](https://mlsp2025-decoding-brain.github.io/) at IEEE MLSP 2025, and led the organization of the **NeurIPS 2025 Competition** [EEG Foundation Challenge: From Cross-Task to Cross-Subject EEG Decoding](https://arxiv.org/abs/2506.19141).

I review for machine learning conferences and journals: NeurIPS (twice), ICLR, ICML, NeuroImage, Imaging Neuroscience, the Journal of Machine Learning Research (JMLR), and the Learning from Time Series for Health workshop at ICLR.
