document.addEventListener('DOMContentLoaded', function() {
    const root = document.documentElement;
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    root.classList.add('js-ready');

    // Overdrive: scroll progress and section choreography.
    const sections = Array.from(document.querySelectorAll('.hero, .workflow-section, .app-section'));
    const sectionNavLinks = Array.from(document.querySelectorAll('nav a[href^="#"]'));
    let scrollFrame = null;

    function updateScrollState() {
        const scrollable = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const progress = Math.min(1, Math.max(0, window.scrollY / scrollable));
        root.style.setProperty('--scroll-progress', progress.toFixed(4));
        root.style.setProperty('--progress-glow', progress > 0.02 && progress < 0.98 ? '1' : '0');

        sections.forEach(section => {
            const rect = section.getBoundingClientRect();
            const viewportCenter = window.innerHeight * 0.54;
            const distance = Math.abs(rect.top + rect.height * 0.32 - viewportCenter);
            const active = distance < Math.min(360, rect.height * 0.72);
            section.classList.toggle('is-current', active);

            const depth = Math.min(1, Math.max(0, 1 - distance / Math.max(1, window.innerHeight)));
            const shell = section.querySelector('.app-visual-shell');
            if (shell && !prefersReducedMotion) {
                shell.style.setProperty('--section-lift', `${(-10 * depth).toFixed(2)}px`);
                shell.style.setProperty('--section-shine', (0.12 + depth * 0.24).toFixed(3));
                shell.style.setProperty('--section-shine-x', `${(18 * depth).toFixed(2)}px`);
            }
        });

        const currentSection = sections.find(section => section.classList.contains('is-current'));
        sectionNavLinks.forEach(link => {
            link.classList.toggle('is-active', Boolean(currentSection && link.getAttribute('href') === `#${currentSection.id}`));
        });
        scrollFrame = null;
    }

    function requestScrollState() {
        if (scrollFrame === null) {
            scrollFrame = window.requestAnimationFrame(updateScrollState);
        }
    }

    if ('IntersectionObserver' in window) {
        const revealObserver = new IntersectionObserver(entries => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('is-visible');
                    revealObserver.unobserve(entry.target);
                }
            });
        }, {
            threshold: 0.22,
            rootMargin: '0px 0px -8% 0px'
        });

        sections.forEach(section => revealObserver.observe(section));
    } else {
        sections.forEach(section => section.classList.add('is-visible'));
    }

    if (!prefersReducedMotion) {
        const hero = document.querySelector('.hero');
        const heroImage = document.querySelector('.hero-image');
        const appIcons = Array.from(document.querySelectorAll('.app-icons .app-icon'));
        const iconDepths = [
            { x: -8, y: 6 },
            { x: 7, y: -8 },
            { x: 10, y: 8 }
        ];

        if (hero && heroImage && appIcons.length) {
            function setHeroMotion(clientX, clientY) {
                const rect = heroImage.getBoundingClientRect();
                const x = Math.max(-1, Math.min(1, ((clientX - rect.left) / rect.width - 0.5) * 2));
                const y = Math.max(-1, Math.min(1, ((clientY - rect.top) / rect.height - 0.5) * 2));
                heroImage.style.setProperty('--hero-tilt-x', `${(x * 5).toFixed(2)}deg`);
                heroImage.style.setProperty('--hero-tilt-y', `${(y * -4).toFixed(2)}deg`);
                heroImage.style.setProperty('--hero-panel-x', `${(x * 5).toFixed(2)}px`);
                heroImage.style.setProperty('--hero-panel-y', `${(y * 5).toFixed(2)}px`);
                heroImage.style.setProperty('--hero-shine-x', `${(x * 16).toFixed(2)}px`);
                heroImage.style.setProperty('--spot-x', `${(50 + x * 22).toFixed(1)}%`);
                heroImage.style.setProperty('--spot-y', `${(50 + y * 18).toFixed(1)}%`);

                appIcons.forEach((icon, index) => {
                    const depth = iconDepths[index] || iconDepths[0];
                    icon.style.setProperty('--icon-x', `${(x * depth.x).toFixed(2)}px`);
                    icon.style.setProperty('--icon-y', `${(y * depth.y).toFixed(2)}px`);
                });
            }

            function resetHeroMotion() {
                heroImage.style.setProperty('--hero-tilt-x', '0deg');
                heroImage.style.setProperty('--hero-tilt-y', '0deg');
                heroImage.style.setProperty('--hero-panel-x', '0px');
                heroImage.style.setProperty('--hero-panel-y', '0px');
                heroImage.style.setProperty('--hero-shine-x', '0px');
                heroImage.style.setProperty('--spot-x', '50%');
                heroImage.style.setProperty('--spot-y', '50%');
                appIcons.forEach(icon => {
                    icon.style.setProperty('--icon-x', '0px');
                    icon.style.setProperty('--icon-y', '0px');
                });
            }

            hero.addEventListener('pointermove', function(e) {
                setHeroMotion(e.clientX, e.clientY);
            });
            hero.addEventListener('pointerleave', resetHeroMotion);
        }
    }

    window.addEventListener('scroll', requestScrollState, { passive: true });
    window.addEventListener('resize', requestScrollState);
    updateScrollState();

    // 语言选择器交互
    const langDropdown = document.querySelector('.lang-dropdown');
    const langToggle = document.querySelector('.lang-toggle');
    const langMenu = document.querySelector('.lang-menu');
    
    if (langToggle && langMenu) {
        function setLanguageMenu(open) {
            langDropdown.classList.toggle('active', open);
            langToggle.setAttribute('aria-expanded', String(open));
        }

        langToggle.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            setLanguageMenu(!langDropdown.classList.contains('active'));
        });
        
        // 点击外部关闭
        document.addEventListener('click', function(e) {
            if (!langDropdown.contains(e.target)) {
                setLanguageMenu(false);
            }
        });

        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape') {
                setLanguageMenu(false);
            }
        });
        
        // 更新当前语言显示
        function updateLangDisplay() {
            const currentLang = localStorage.getItem('language') || 'zh';
            const langNames = {
                'zh': '中文',
                'en': 'English',
                'ja': '日本語'
            };
            const langCurrent = document.querySelector('.lang-current');
            if (langCurrent) {
                langCurrent.textContent = langNames[currentLang] || '中文';
            }
        }
        
        // 监听语言变化
        window.addEventListener('storage', updateLangDisplay);
        updateLangDisplay();
        
        // 语言切换后更新显示
        const langButtons = document.querySelectorAll('.lang-btn');
        langButtons.forEach(btn => {
            btn.addEventListener('click', function() {
                setLanguageMenu(false);
                setTimeout(updateLangDisplay, 100);
            });
        });
    }
    
    // 平滑滚动功能
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            
            const targetId = this.getAttribute('href');
            if(targetId === '#') return;
            
            const targetElement = document.querySelector(targetId);
            if(targetElement) {
                const scrollToTarget = function() {
                    const rect = targetElement.getBoundingClientRect();
                    const targetTop = rect.top + window.scrollY;
                    window.scrollTo({
                        top: targetTop - 80,
                        behavior: prefersReducedMotion ? 'auto' : 'smooth'
                    });
                };

                document.body.classList.add('page-wake');
                window.setTimeout(function() {
                    document.body.classList.remove('page-wake');
                }, 520);

                if (document.startViewTransition && !prefersReducedMotion) {
                    document.startViewTransition(scrollToTarget);
                } else {
                    scrollToTarget();
                }
            }
        });
    });

    // 下拉菜单交互增强
    const dropdown = document.querySelector('.dropdown');
    const dropdownToggle = document.querySelector('.dropdown-toggle');
    const dropdownMenu = document.querySelector('.dropdown-menu');
    
    if (dropdown && dropdownToggle && dropdownMenu) {
        function setPrivacyMenu(open) {
            dropdown.classList.toggle('active', open);
            dropdownToggle.setAttribute('aria-expanded', String(open));
        }

        dropdown.addEventListener('mouseenter', function() {
            if (window.innerWidth > 768) setPrivacyMenu(true);
        });

        dropdown.addEventListener('mouseleave', function() {
            if (window.innerWidth > 768) setPrivacyMenu(false);
        });

        dropdown.addEventListener('focusout', function(e) {
            if (!dropdown.contains(e.relatedTarget)) {
                setPrivacyMenu(false);
            }
        });

        dropdownToggle.addEventListener('click', function(e) {
            e.preventDefault();
            setPrivacyMenu(!dropdown.classList.contains('active'));
        });
        
        // 点击外部关闭下拉菜单
        document.addEventListener('click', function(e) {
            if (!dropdown.contains(e.target)) {
                setPrivacyMenu(false);
            }
        });

        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape') {
                setPrivacyMenu(false);
            }
        });
        
        // 窗口大小改变时重置下拉菜单状态
        window.addEventListener('resize', function() {
            setPrivacyMenu(false);
        });
    }

    // 添加滚动时的渐入效果
    const fadeInElements = document.querySelectorAll('.feature-card, .screenshot');
    
    function checkFade() {
        fadeInElements.forEach(element => {
            const elementTop = element.getBoundingClientRect().top;
            const elementVisible = 150;
            
            if (elementTop < window.innerHeight - elementVisible) {
                element.classList.add('visible');
            }
        });
    }
    
    // 在加载时添加可见性类
    fadeInElements.forEach(element => {
        element.classList.add('fade-in');
    });
    
    // 监听滚动事件
    window.addEventListener('scroll', checkFade);
    
    // 初始检查
    checkFade();
});
