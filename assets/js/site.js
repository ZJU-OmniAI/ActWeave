(() => {
  'use strict';
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
  const phaseCards = [...document.querySelectorAll('[data-phase]')];
  const colors = ['var(--intent)', 'var(--program)', 'var(--evidence)'];
  const phaseWeave = document.getElementById('phase-weave');
  let phase = 0;
  let angle = 0;
  let animationFrame;
  function weave(svg, offset) {
    const length = svg.clientWidth * 110 / svg.clientHeight;
    svg.setAttribute('viewBox', `0 0 ${length} 110`);
    offset %= Math.PI * 2;
    const amplitude = 25;
    const period = 180;
    const width = 4.5;
    const shifts = colors.map((_, index) => index * Math.PI * 2 / 3);
    const point = (position, index) => {
      const wave = Math.sin(position / period * Math.PI * 2 + offset + shifts[index]) * amplitude;
      return `${position},${55 + wave}`;
    };
    const path = (from, to, index, samples) => Array.from({length:samples + 1}, (_, step) => `${step ? 'L' : 'M'}${point(from + (to - from) * step / samples, index)}`).join(' ');
    const opacity = index => index === phase ? 1 : .46;
    const cuts = colors.map(() => []);
    for (let a = 0; a < 3; a++) {
      for (let b = a + 1; b < 3; b++) {
        for (let turn = -4; turn < Math.ceil(length * 2 / period) + 6; turn++) {
          const position = (Math.PI / 2 - (shifts[a] + shifts[b]) / 2 - offset + turn * Math.PI) * period / (Math.PI * 2);
          if (position < -8 || position > length + 8) continue;
          const angleAtCrossing = position / period * Math.PI * 2 + offset;
          const front = Math.cos(angleAtCrossing + shifts[a]) > Math.cos(angleAtCrossing + shifts[b]) ? a : b;
          const back = front === a ? b : a;
          const crossing = path(position - 4, position + 4, front, 8);
          cuts[back].push(`<path d="${crossing}" fill="none" stroke="black" stroke-width="${width * 2.15}" stroke-linecap="round"/>`);
        }
      }
    }
    const masks = cuts.map((segments, index) => `<mask id="${svg.id}-strand-${index}" maskUnits="userSpaceOnUse" x="0" y="0" width="${length}" height="110"><rect width="${length}" height="110" fill="white"/>${segments.join('')}</mask>`).join('');
    svg.innerHTML = `<defs>${masks}</defs>` + colors.map((color, index) => `<path d="${path(-width,length + width,index,Math.ceil(length / 3))}" fill="none" stroke="${color}" stroke-width="${width}" stroke-opacity="${opacity(index)}" stroke-linecap="round" mask="url(#${svg.id}-strand-${index})"/>`).join('');
  }
  function setPhase(index) {
    phase = index;
    phaseCards.forEach((card, i) => {
      card.setAttribute('aria-pressed', String(i === index));
    });
    cancelAnimationFrame(animationFrame);
    const startAngle = angle;
    const fullTurn = Math.PI * 2;
    const targetPhase = index * fullTurn / 3;
    const delta = ((targetPhase - angle) % fullTurn + fullTurn) % fullTurn;
    const target = angle + (delta < .01 ? fullTurn : delta);
    if (reducedMotion.matches) { angle = targetPhase; weave(phaseWeave, angle); return; }
    const started = performance.now();
    const animate = now => {
      const progress = Math.min(1, (now - started) / 1100);
      angle = startAngle + (target - startAngle) * (1 - Math.pow(1 - progress, 3));
      weave(phaseWeave, angle);
      if (progress < 1) animationFrame = requestAnimationFrame(animate);
      else angle %= fullTurn;
    };
    animationFrame = requestAnimationFrame(animate);
  }
  phaseCards.forEach((card, index) => {
    card.addEventListener('pointerenter', event => { if (event.pointerType === 'mouse') setPhase(index); });
    card.addEventListener('focus', () => setPhase(index));
    card.addEventListener('click', () => setPhase(index));
    card.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); setPhase(index); }
    });
  });
  weave(phaseWeave, angle);
  new ResizeObserver(() => weave(phaseWeave, angle)).observe(phaseWeave);
  function updateTilt() {
    document.querySelectorAll('.tilt-surface').forEach(element => {
      if (reducedMotion.matches || !finePointer.matches) {
        if (element.vanillaTilt) element.vanillaTilt.destroy();
      } else if (!element.vanillaTilt) {
        VanillaTilt.init(element, {max:6, perspective:1100, scale:1.015, speed:450, glare:false, gyroscope:false});
      }
    });
  }
  updateTilt();
  reducedMotion.addEventListener('change', updateTilt);
  finePointer.addEventListener('change', updateTilt);
  const technologies = [
    {name:'Astra',role:'Online decisions',icon:'intent',color:'intent',description:'Chooses which objects to act on, writes programs, and revises them when the observed effects differ from the plan.'},
    {name:'Effect Thread',role:'Operation identity',icon:'link',color:'intent',description:'Keeps the goal, assumptions, and expected effects linked to the program and evidence as the operation is revised.'},
    {name:'Persistent Python',role:'Program execution',icon:'code',color:'program',description:'Runs conditional programs over one or more operations. Variables and functions carry across program segments within the episode.'},
    {name:'Execution Evidence',role:'Action records',icon:'layers',color:'evidence',description:'Links actual action steps, measurements, and errors to the program and operation revision that produced them.'},
    {name:'Visual Review',role:'Effect interpretation',icon:'eye',color:'evidence',description:'Brings source frames and relevant action records together when Astra needs to check an effect before deciding what to do next.'},
    {name:'Episode Context',role:'Task and observations',icon:'camera',color:'intent',description:'Starts each episode with the official task description, current RGB views, and public robot state.'}
  ];
  document.getElementById('technology-cards').innerHTML = [...technologies, ...technologies].map((item, position) => `<article class="swiper-slide tech-card" data-index="${position % technologies.length}" style="--tech-color:var(--${item.color})"><span class="tech-category">${item.role}</span><div class="tech-symbol"><svg aria-hidden="true"><use href="#i-${item.icon}"/></svg></div><h3>${item.name}</h3><p>${item.description}</p></article>`).join('');
  const carousel = new Swiper('#technology-carousel', {
    effect:'coverflow', centeredSlides:true, slidesPerView:'auto', loop:true, initialSlide:technologies.length + 1,
    speed:reducedMotion.matches ? 0 : 650, grabCursor:true, loopAdditionalSlides:1, loopPreventsSliding:false,
    coverflowEffect:{rotate:24, stretch:55, depth:180, scale:.9, slideShadows:false},
    keyboard:{enabled:true, onlyInViewport:true},
    a11y:{slideLabelMessage:''},
    on:{setTranslate(swiper) {
      for (const slide of swiper.slides) {
        const visible = Math.abs(slide.progress) < 3.5;
        slide.style.opacity = visible ? '1' : '0';
        slide.style.pointerEvents = visible ? 'auto' : 'none';
        slide.setAttribute('aria-hidden', String(slide !== swiper.slides[swiper.activeIndex]));
      }
    }}
  });
  carousel.slides.forEach(slide => slide.addEventListener('click', () => {
    if (!carousel.allowClick) return;
    const offset = carousel.slides.indexOf(slide) - carousel.activeIndex;
    if (!offset) return;
    carousel.loopFix({direction:offset < 0 ? 'prev' : 'next'});
    carousel.wrapperEl.getBoundingClientRect();
    carousel.slideTo(carousel.slides.indexOf(slide));
  }));
  const cases = [
    {stem:'nesting-dolls',title:'Nesting dolls',description:'Arrange the dolls in size order. Successive grasps and placements must establish the new ordering while preserving the positions of dolls already arranged.'},
    {stem:'stack-bowls',title:'Stack bowls',description:'Acquire each bowl at its rim, transfer it over the stack, then release and withdraw. Retention during transport gives way to stable support after placement.'},
    {stem:'build-tower',title:'Build a tower',description:'Build a supported structure one tier at a time. Position the supports, bridge them with boards, and place the top pieces while preserving the structure beneath.'},
    {stem:'swap-t',title:'Swap T-shaped blocks',description:'Exchange the two blocks using both arms. Preserve each target orientation and coordinate the transfers so the blocks reach their opposite destinations.'},
    {stem:'cover-blocks',title:'Cover and uncover blocks',description:'Cover the blocks from left to right while retaining their color identities, then uncover them in the requested red, green, and blue order.'},
    {stem:'align-blocks',title:'Align blocks',description:'Use a set square to push three blocks into a straight row. The tool must establish the object alignment before the arm returns to its initial pose.'},
    {stem:'pour-liquid',title:'Pour liquid',description:'Grasp the bottle, bring its opening over the cup, and tilt it to transfer the liquid. The operation connects the bottle pose to the changing physical effect at the cup.'},
    {stem:'play-xylophone',title:'Play the xylophone',description:'Pick up the mallet and strike the keys from left to right. Tool acquisition and ordered contacts form a sequence of physical operations.'}
  ];
  const deck = document.getElementById('case-deck');
  deck.innerHTML = cases.map(item => `<li role="button" aria-label="${item.title}: next case" tabindex="-1"><article class="case-paper"><img src="assets/media/${item.stem}-poster.jpg" alt="${item.title} in RoboDojo" draggable="false" width="640" height="480"><div class="case-paper-bottom"><h4>${item.title}</h4></div></article></li>`).join('');
  let caseIndex = 0;
  let caseVisible = false;
  let switching = false;
  function updateMedia() {
    [...deck.children].forEach((card,index) => {
      const active = index === caseIndex;
      const animated = active && !reducedMotion.matches && caseVisible && !document.hidden;
      const url = `assets/media/${cases[index].stem}${animated ? '.gif' : '-poster.jpg'}`;
      const image = card.querySelector('img');
      if (image.getAttribute('src') !== url) image.src = url;
      card.setAttribute('aria-hidden', String(!active));
      card.tabIndex = active ? 0 : -1;
      card.style.pointerEvents = active ? 'auto' : 'none';
    });
  }
  function updateCase(index) {
    switching = false;
    caseIndex = index;
    document.getElementById('case-description').textContent = cases[index].description;
    updateMedia();
    if (deck.contains(document.activeElement)) deck.children[index].focus({preventScroll:true});
  }
  const stack = new ElastiStack(deck, {distDragBack:100, distDragMax:260, onUpdateStack:updateCase});
  function nextCase() {
    if (switching || !stack.draggie.isEnabled) return;
    switching = true;
    stack.draggie.position.x = 150;
    stack.draggie.position.y = -25;
    stack._moveAway(stack.draggie);
  }
  let pressPosition;
  let dragged = false;
  deck.addEventListener('pointerdown', event => { pressPosition = [event.clientX, event.clientY]; dragged = false; });
  deck.addEventListener('pointermove', event => {
    if (pressPosition && Math.hypot(event.clientX - pressPosition[0], event.clientY - pressPosition[1]) > 6) dragged = true;
  });
  deck.addEventListener('click', () => { if (!dragged) nextCase(); });
  deck.addEventListener('keydown', event => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    nextCase();
  });
  new IntersectionObserver(entries => {caseVisible = entries[0].isIntersecting; updateMedia();}, {threshold:.15}).observe(deck);
  document.addEventListener('visibilitychange', updateMedia);
  updateCase(0);
  const results = [
    {dimension:'Generalization',sr:[20.83,68.75],score:[23.75,72.19]},
    {dimension:'Precision',sr:[25.00,53.13],score:[32.81,58.13]},
    {dimension:'Long-Horizon',sr:[25.00,65.63],score:[42.81,75.47]},
    {dimension:'Memory',sr:[75.00,100.00],score:[76.25,100.00]},
    {dimension:'Overall',sr:[36.46,71.88],score:[43.91,76.45]}
  ];
  const resultCharts = document.querySelectorAll('.result-chart');
  resultCharts.forEach(chart => {
    const metric = chart.dataset.metric;
    chart.querySelector('.result-rows').innerHTML = results.map((row,index) => `<div class="result-row${index === results.length - 1 ? ' result-overall' : ''}"><h4>${row.dimension}</h4><div class="result-bars">${row[metric].map((value,series) => `<div class="result-bar ${series ? 'actweave-bar' : 'baseline-bar'}" style="--value:${value}%;--delay:${index * 65 + series * 45}ms" role="img" aria-label="${row.dimension}, ${series ? 'ActWeave' : 'Baseline'} ${metric === 'sr' ? 'SR' : 'Score'}: ${value.toFixed(2)}${metric === 'sr' ? '%' : ''}"><span class="result-fill" aria-hidden="true"></span><span class="result-value" aria-hidden="true">${value.toFixed(2)}</span></div>`).join('')}</div></div>`).join('');
  });
  const resultObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.intersectionRatio >= .25) entry.target.classList.add('is-revealed');
      else if (!entry.isIntersecting) entry.target.classList.remove('is-revealed');
    });
  }, {threshold:[0,.25]});
  resultCharts.forEach(chart => resultObserver.observe(chart));
  const navigation = [...document.querySelectorAll('.rail-link')];
  const sections = navigation.map(link => document.querySelector(link.getAttribute('href')));
  let scrollPending = false;
  function updateNavigation() {
    let active = 0;
    sections.forEach((section,index) => {if(section.getBoundingClientRect().top < innerHeight * .35) active = index;});
    if(scrollY + innerHeight >= document.documentElement.scrollHeight - 8) active = sections.length - 1;
    navigation.forEach((link,index) => {
      link.classList.toggle('active',index === active);
      if(index === active) link.setAttribute('aria-current','location'); else link.removeAttribute('aria-current');
    });
    scrollPending = false;
  }
  addEventListener('scroll', () => {if(!scrollPending){scrollPending = true; requestAnimationFrame(updateNavigation);}}, {passive:true});
  updateNavigation();
})();
