---
layout: profile
title: Projects · Liying Wang
description: Projects by Liying Wang, including the Ziyu learning app and Terrain Impact Lab simulation.
section: projects
permalink: /project/
---

<section class="project-page profile-shell" aria-labelledby="project-page-title">
  <header class="project-page-heading">
    <p class="folio">Selected work</p>
    <h1 id="project-page-title">Projects</h1>
    <p>Explore the <a href="{{ '/atlas/#overview' | relative_url }}">Atlas</a> and <a href="{{ '/blog/' | relative_url }}?type=notebook">worked examples</a>, or try a project below.</p>
  </header>
  {% for project in site.data.projects %}{% include project-card.html project=project heading_tag='h2' %}{% endfor %}
  <section class="project-archive" aria-labelledby="earlier-projects-title">
    <h2 id="earlier-projects-title">Earlier projects</h2>
    <ul>
      {% for p in site.project %}{% unless p.project_id or p.title == "project Template" or p.title == "Computer Vision Cancer Identification Project" %}
      <li><a href="{{ p.url | relative_url }}">{% if p.title == "强化学习环境" %}MARL · Reinforcement learning environment{% else %}{{ p.title | escape }}{% endif %}</a></li>
      {% endunless %}{% endfor %}
    </ul>
  </section>
</section>
