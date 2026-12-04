---
layout: profile
title: Projects · Liying Wang
description: Research frameworks, simulations, and learning tools by Liying Wang, including FS-EWC, Terrain Impact Lab, and Ziyu.
section: projects
permalink: /project/
---

<section class="project-page profile-shell" aria-labelledby="project-page-title">
  <header class="project-page-heading">
    <p class="section-kicker">Ideas in practice</p>
    <h1 id="project-page-title">Projects</h1>
    <p>Research frameworks, interactive simulations, and learning tools.</p>
  </header>
  {% for project in site.data.projects %}{% include project-card.html project=project heading_tag='h2' %}{% endfor %}
  <section class="project-archive" aria-labelledby="earlier-projects-title">
    <h2 id="earlier-projects-title">Earlier projects</h2>
    <ul>
      {% for p in site.project %}{% unless p.project_id or p.title == "project Template" %}
      <li><a href="{{ p.url | relative_url }}">{{ p.title }}</a></li>
      {% endunless %}{% endfor %}
    </ul>
  </section>
</section>
