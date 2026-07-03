// 多语言数据
const translations = {
    zh: {
        pageTitle: "Linellae 智能 - 信息整理与学习工具",
        // 导航
        nav: {
            apps: "我们的应用",
            aeterna: "Aeterna",
            ondoku: "OnDoku 音读",
            linellae: "Linellae",
            recallbox: "RecallBox",
            privacy: "隐私政策"
        },
        // Hero 区域
        hero: {
            eyebrow: "让秩序，安静地到来",
            title: "让散落的信息回到秩序。",
            subtitle: "截图、词汇、链接与线索，在三个产品中形成清晰秩序。",
            welcome: "新推出 Aeterna skill，您的 agent 共享记忆层",
            workflowBtn: "查看三个产品",
            aeternaBtn: "查看Aeterna"
        },
        // 应用概览
        appsOverview: {
            title: "我们的应用",
            subtitle: "三款围绕日常知识工作的独立应用"
        },
        aeterna: {
            kickerLabel: "Aeterna",
            featuredLabel: "最新推出",
            title: "让 AI Agent 共享同一份长期记忆。",
            transitionLabel: "查看我的app",
            description: "Aeterna Memory 把用户确认保存的长期记忆写入 agent 中立的 Markdown 目录，让 Codex、Claude Code、Cursor 等运行时读取同一份上下文。",
            primary: "安装 Skill",
            secondary: "查看文档",
            terminalLabel: "Skill install",
            terminalMeta: "Node.js · 18+",
            points: {
                oneTag: "Shared",
                oneTitle: "跨 agent 共享",
                oneDesc: "多个 agent 指向同一个 AETERNA_HOME，就能读写同一份记忆。",
                twoTag: "Portable",
                twoTitle: "Markdown 优先",
                twoDesc: "长期记忆、handoff、snapshot 与 policy 都是可迁移的 Markdown 文件。",
                threeTag: "Lean",
                threeTitle: "低 token 加载",
                threeDesc: "用 load、snapshot、handoff 和 cadence 控制上下文成本。"
            }
        },
        workflow: {
            kicker: "三个产品",
            title: "不同类型的信息，各自归位。",
            captureLabel: "RecallBox",
            captureTitle: "截图与临时线索",
            captureDesc: "遇到截图、剪贴板内容或待办线索时，把它们收进可检索的知识卡片。",
            understandLabel: "Linellae",
            understandTitle: "网页链接与资讯",
            understandDesc: "遇到文章、书签或 Hacker News 信息流时，提炼重点和上下文，减少收藏后的遗忘。",
            learnLabel: "OnDoku",
            learnTitle: "日语词汇与长期学习",
            learnDesc: "遇到需要反复记忆的读音和词汇时，把它们放进稳定的复习节奏。"
        },
        philosophy: {
            kicker: "统一的工作方式",
            title: "安静捕捉，深入理解，需要时回到知识。"
        },
        // OnDoku
        ondoku: {
            title: "OnDoku 音读",
            subtitle: "日语音读与词汇训练工具",
            description: "用中文拼音辅助理解日语音读，把吴音、汉音和词汇复习放进稳定的练习节奏。",
            features: {
                language: "中文拼音辅助理解读音",
                volume: "吴音、汉音对照",
                graduation: "N1-N5 词汇复习"
            },
            privacyLink: "查看隐私政策"
        },
        // Linellae
        linellae: {
            title: "Linellae",
            subtitle: "AI 书签与资讯理解工具",
            description: "把链接、书签和 Hacker News 信息流转化为可回顾的线索，减少收藏后的遗忘。",
            features: {
                brain: "链接内容 AI 摘要",
                bookmark: "书签与资讯线索整理",
                newspaper: "Hacker News 趋势回看"
            }
        },
        // RecallBox
        recallbox: {
            title: "RecallBox",
            subtitle: "截图知识库与待办整理工具",
            description: "把截图、剪贴板和快捷指令导入集中成知识卡片，保留线索，也保留下一步行动。",
            features: {
                images: "收纳截图、剪贴板与快捷指令",
                brain: "AI 提炼结构化知识卡片",
                calendar: "搜索、标签与待办线索"
            },
        },
        // 页脚
        footer: {
            rights: "保留所有权利",
            contact: "联系我们",
            ondokuPrivacy: "OnDoku 隐私政策",
            linellaePrivacy: "Linellae 隐私政策",
            recallboxPrivacy: "RecallBox 隐私政策"
        }
    },
    en: {
        pageTitle: "Linellae Intelligence - Tools for Information and Learning",
        nav: {
            apps: "Our Apps",
            aeterna: "Aeterna",
            ondoku: "OnDoku",
            linellae: "Linellae",
            recallbox: "RecallBox",
            privacy: "Privacy Policy"
        },
        hero: {
            eyebrow: "Let order arrive quietly.",
            title: "Bring scattered information back into order.",
            subtitle: "Screenshots, vocabulary, links, and signals become clearer across three focused products.",
            welcome: "New: Aeterna skill — a shared memory layer for your agents.",
            workflowBtn: "View three products",
            aeternaBtn: "View Aeterna"
        },
        appsOverview: {
            title: "Our Apps",
            subtitle: "Three focused apps for everyday knowledge work"
        },
        aeterna: {
            kickerLabel: "Aeterna",
            featuredLabel: "Just launched",
            title: "Shared long-term memory for AI agents.",
            transitionLabel: "View my apps",
            description: "Aeterna Memory writes approved durable memories into an agent-neutral Markdown directory, so Codex, Claude Code, Cursor, and other runtimes can read the same context.",
            primary: "Install skill",
            secondary: "Read docs",
            terminalLabel: "Skill install",
            terminalMeta: "Node.js · 18+",
            points: {
                oneTag: "Shared",
                oneTitle: "Cross-agent sharing",
                oneDesc: "Point multiple agents at the same AETERNA_HOME and they can read and write one shared memory.",
                twoTag: "Portable",
                twoTitle: "Markdown first",
                twoDesc: "Durable memory, handoff, snapshot, and policy stay portable as plain Markdown files.",
                threeTag: "Lean",
                threeTitle: "Low-token loading",
                threeDesc: "Use load, snapshot, handoff, and cadence to control context cost."
            }
        },
        workflow: {
            kicker: "Three products",
            title: "Different information lands where it belongs.",
            captureLabel: "RecallBox",
            captureTitle: "Screenshots and temporary cues",
            captureDesc: "When you meet screenshots, clipboard content, or task cues, turn them into searchable knowledge cards.",
            understandLabel: "Linellae",
            understandTitle: "Links and information streams",
            understandDesc: "When you save articles, bookmarks, or Hacker News signals, extract the key points and context before they become clutter.",
            learnLabel: "OnDoku",
            learnTitle: "Japanese vocabulary and long-term learning",
            learnDesc: "When a reading or word needs repetition, place it into a steady review rhythm."
        },
        philosophy: {
            kicker: "A shared way of working",
            title: "Capture quietly. Understand deeply. Return when needed."
        },
        ondoku: {
            title: "OnDoku",
            subtitle: "Japanese on-yomi and vocabulary training",
            description: "OnDoku uses pinyin-assisted study to make Japanese on-yomi readings easier to understand, then turns Go-on, Kan-on, and vocabulary review into a steady routine.",
            features: {
                language: "Pinyin-assisted reading cues",
                volume: "Go-on and Kan-on comparison",
                graduation: "N1-N5 vocabulary review"
            },
            privacyLink: "View Privacy Policy"
        },
        linellae: {
            title: "Linellae",
            subtitle: "AI bookmarks and information understanding",
            description: "Linellae turns links, bookmarks, and Hacker News streams into signals you can revisit, reducing the chance that saved information is forgotten.",
            features: {
                brain: "AI summaries for links",
                bookmark: "Bookmark and feed signals",
                newspaper: "Hacker News trend recall"
            }
        },
        recallbox: {
            title: "RecallBox",
            subtitle: "Screenshot knowledge base and task organizer",
            description: "RecallBox turns screenshots, clipboard content, and Shortcuts imports into knowledge cards, preserving both context and next actions.",
            features: {
                images: "Screenshots, clipboard, and Shortcuts",
                brain: "Structured AI knowledge cards",
                calendar: "Search, tags, and task cues"
            },
        },
        footer: {
            rights: "All rights reserved",
            contact: "Contact Us",
            ondokuPrivacy: "OnDoku Privacy Policy",
            linellaePrivacy: "Linellae Privacy Policy",
            recallboxPrivacy: "RecallBox Privacy Policy"
        }
    },
    ja: {
        pageTitle: "Linellae Intelligence - 情報整理と学習のためのツール",
        nav: {
            apps: "私たちのアプリ",
            aeterna: "Aeterna",
            ondoku: "OnDoku 音読",
            linellae: "Linellae",
            recallbox: "RecallBox",
            privacy: "プライバシーポリシー"
        },
        hero: {
            eyebrow: "秩序は、静かにやって来る。",
            title: "散らばった情報を、秩序ある形へ。",
            subtitle: "スクリーンショット、語彙、リンク、手がかりを、3つのプロダクトで整理された形へ。",
            welcome: "新リリース: Aeterna skill —— agent の共有メモリ層。",
            workflowBtn: "3つのプロダクトを見る",
            aeternaBtn: "Aeterna を見る"
        },
        appsOverview: {
            title: "私たちのアプリ",
            subtitle: "日々の知識作業を支える3つのアプリ"
        },
        aeterna: {
            kickerLabel: "Aeterna",
            featuredLabel: "最新リリース",
            title: "AI Agent が同じ長期記憶を共有するために。",
            transitionLabel: "アプリを見る",
            description: "Aeterna Memory は、ユーザーが保存を承認した長期記憶を agent 中立の Markdown ディレクトリに書き込み、Codex、Claude Code、Cursor などが同じ文脈を読めるようにします。",
            primary: "Skill をインストール",
            secondary: "ドキュメントを見る",
            terminalLabel: "Skill install",
            terminalMeta: "Node.js · 18+",
            points: {
                oneTag: "Shared",
                oneTitle: "Agent 間で共有",
                oneDesc: "複数の agent が同じ AETERNA_HOME を参照すれば、同じ記憶を読み書きできます。",
                twoTag: "Portable",
                twoTitle: "Markdown 優先",
                twoDesc: "長期記憶、handoff、snapshot、policy は移行しやすい Markdown ファイルです。",
                threeTag: "Lean",
                threeTitle: "低 token 読み込み",
                threeDesc: "load、snapshot、handoff、cadence でコンテキストコストを制御します。"
            }
        },
        workflow: {
            kicker: "3つのプロダクト",
            title: "情報の種類ごとに、置き場所を分ける。",
            captureLabel: "RecallBox",
            captureTitle: "スクリーンショットと一時的な手がかり",
            captureDesc: "スクリーンショット、クリップボード内容、タスクの手がかりを、検索できる知識カードに整理します。",
            understandLabel: "Linellae",
            understandTitle: "リンクと情報流",
            understandDesc: "記事、ブックマーク、Hacker News の情報を保存するとき、要点と文脈を抽出して埋もれにくくします。",
            learnLabel: "OnDoku",
            learnTitle: "日本語語彙と長期学習",
            learnDesc: "繰り返し覚えたい読みや語彙を、安定した復習リズムに置きます。"
        },
        philosophy: {
            kicker: "共通する使い方",
            title: "静かに集め、深く理解し、必要なときに知識へ戻る。"
        },
        ondoku: {
            title: "OnDoku 音読",
            subtitle: "日本語音読と語彙のトレーニング",
            description: "中国語ピンインで日本語音読の理解を助け、呉音、漢音、語彙復習を安定した練習の流れにします。",
            features: {
                language: "ピンイン補助で読みを理解",
                volume: "呉音・漢音の比較",
                graduation: "N1-N5語彙の復習"
            },
            privacyLink: "プライバシーポリシーを表示"
        },
        linellae: {
            title: "Linellae",
            subtitle: "AIブックマークと情報理解ツール",
            description: "リンク、ブックマーク、Hacker News の情報流を後から見返せる手がかりに変え、保存した情報の埋もれを減らします。",
            features: {
                brain: "リンク内容のAI要約",
                bookmark: "ブックマークと情報流を整理",
                newspaper: "Hacker Newsの傾向を見返し"
            }
        },
        recallbox: {
            title: "RecallBox",
            subtitle: "スクリーンショット知識ベースとタスク整理",
            description: "スクリーンショット、クリップボード、Shortcuts 経由の取り込みを知識カードにまとめ、文脈と次の行動を残します。",
            features: {
                images: "スクリーンショット、クリップボード、Shortcuts",
                brain: "AIによる構造化知識カード",
                calendar: "検索、タグ、タスクの手がかり"
            },
        },
        footer: {
            rights: "全著作権所有",
            contact: "お問い合わせ",
            ondokuPrivacy: "OnDoku プライバシーポリシー",
            linellaePrivacy: "Linellae プライバシーポリシー",
            recallboxPrivacy: "RecallBox プライバシーポリシー"
        }
    }
};

// 获取当前语言
function getCurrentLanguage() {
    return localStorage.getItem('language') || 'zh';
}

// 设置语言
function setLanguage(lang) {
    localStorage.setItem('language', lang);
    document.documentElement.lang = lang;
    updatePageContent();
}

// 更新页面内容
function updatePageContent() {
    const lang = getCurrentLanguage();
    const t = translations[lang];
    
    if (!t) return;

    document.title = t.pageTitle;
    
    // 更新导航
    const navElements = {
        'nav-apps': t.nav.apps,
        'nav-aeterna': t.nav.aeterna,
        'nav-ondoku': t.nav.ondoku,
        'nav-linellae': t.nav.linellae,
        'nav-recallbox': t.nav.recallbox,
        'nav-privacy': t.nav.privacy
    };
    
    Object.keys(navElements).forEach(key => {
        const element = document.getElementById(key);
        if (element) {
            // 如果是下拉菜单的标题，只更新文本，保留图标
            if (key === 'nav-privacy' && element.querySelector('i')) {
                const icon = element.querySelector('i');
                element.innerHTML = navElements[key] + ' ';
                element.appendChild(icon);
            } else {
                element.textContent = navElements[key];
            }
        }
    });
    
    // 更新下拉菜单中的链接
    const navOndokuPrivacy = document.getElementById('nav-ondoku-privacy');
    const navLinellaePrivacy = document.getElementById('nav-linellae-privacy');
    const navRecallboxPrivacy = document.getElementById('nav-recallbox-privacy');
    if (navOndokuPrivacy) navOndokuPrivacy.textContent = t.footer.ondokuPrivacy;
    if (navLinellaePrivacy) navLinellaePrivacy.textContent = t.footer.linellaePrivacy;
    if (navRecallboxPrivacy) navRecallboxPrivacy.textContent = t.footer.recallboxPrivacy;
    
    // 更新 Hero 区域
    const heroTitle = document.getElementById('hero-title');
    const heroEyebrow = document.getElementById('hero-eyebrow');
    const heroSubtitle = document.getElementById('hero-subtitle');
    const heroWelcome = document.getElementById('hero-welcome');
    const workflowBtn = document.getElementById('hero-workflow-btn');
    const aeternaBtn = document.getElementById('hero-aeterna-btn');

    if (heroEyebrow) heroEyebrow.textContent = t.hero.eyebrow;
    if (heroTitle) heroTitle.textContent = t.hero.title;
    if (heroSubtitle) heroSubtitle.textContent = t.hero.subtitle;
    if (heroWelcome) heroWelcome.textContent = t.hero.welcome;
    if (workflowBtn) workflowBtn.textContent = t.hero.workflowBtn;
    if (aeternaBtn) aeternaBtn.textContent = t.hero.aeternaBtn;
    
    // 更新应用概览
    const appsTitle = document.getElementById('apps-title');
    const appsSubtitle = document.getElementById('apps-subtitle');
    if (appsTitle) appsTitle.textContent = t.appsOverview.title;
    if (appsSubtitle) appsSubtitle.textContent = t.appsOverview.subtitle;

    // 更新 Aeterna Skill 区域
    const aeternaElements = {
        'aeterna-kicker-label': t.aeterna.kickerLabel,
        'aeterna-featured-label': t.aeterna.featuredLabel,
        'transition-cta-label': t.aeterna.transitionLabel,
        'aeterna-title': t.aeterna.title,
        'aeterna-description': t.aeterna.description,
        'aeterna-primary-link': t.aeterna.primary,
        'aeterna-secondary-link': t.aeterna.secondary,
        'aeterna-terminal-label': t.aeterna.terminalLabel,
        'aeterna-terminal-meta': t.aeterna.terminalMeta,
        'aeterna-point-one-tag': t.aeterna.points.oneTag,
        'aeterna-point-one-title': t.aeterna.points.oneTitle,
        'aeterna-point-one-desc': t.aeterna.points.oneDesc,
        'aeterna-point-two-tag': t.aeterna.points.twoTag,
        'aeterna-point-two-title': t.aeterna.points.twoTitle,
        'aeterna-point-two-desc': t.aeterna.points.twoDesc,
        'aeterna-point-three-tag': t.aeterna.points.threeTag,
        'aeterna-point-three-title': t.aeterna.points.threeTitle,
        'aeterna-point-three-desc': t.aeterna.points.threeDesc
    };

    Object.keys(aeternaElements).forEach(key => {
        const element = document.getElementById(key);
        if (element) element.textContent = aeternaElements[key];
    });

    // 更新 Workflow 区域
    const workflowElements = {
        'workflow-kicker': t.workflow.kicker,
        'workflow-title': t.workflow.title,
        'workflow-capture-label': t.workflow.captureLabel,
        'workflow-capture-title': t.workflow.captureTitle,
        'workflow-capture-desc': t.workflow.captureDesc,
        'workflow-understand-label': t.workflow.understandLabel,
        'workflow-understand-title': t.workflow.understandTitle,
        'workflow-understand-desc': t.workflow.understandDesc,
        'workflow-learn-label': t.workflow.learnLabel,
        'workflow-learn-title': t.workflow.learnTitle,
        'workflow-learn-desc': t.workflow.learnDesc
    };

    Object.keys(workflowElements).forEach(key => {
        const element = document.getElementById(key);
        if (element) element.textContent = workflowElements[key];
    });

    const philosophyKicker = document.getElementById('philosophy-kicker');
    const philosophyTitle = document.getElementById('philosophy-title');
    if (philosophyKicker) philosophyKicker.textContent = t.philosophy.kicker;
    if (philosophyTitle) philosophyTitle.textContent = t.philosophy.title;
    
    // 更新 OnDoku
    const ondokuTitle = document.getElementById('ondoku-title');
    const ondokuSubtitle = document.getElementById('ondoku-subtitle');
    const ondokuDesc = document.getElementById('ondoku-description');
    const ondokuPrivacy = document.getElementById('ondoku-privacy');
    
    if (ondokuTitle) ondokuTitle.textContent = t.ondoku.title;
    if (ondokuSubtitle) ondokuSubtitle.textContent = t.ondoku.subtitle;
    if (ondokuDesc) ondokuDesc.textContent = t.ondoku.description;
    if (ondokuPrivacy) ondokuPrivacy.textContent = t.ondoku.privacyLink;
    
    // 更新 OnDoku 特性列表
    const ondokuFeatures = document.querySelectorAll('#ondoku-features li');
    if (ondokuFeatures.length >= 3) {
        ondokuFeatures[0].querySelector('span').textContent = t.ondoku.features.language;
        ondokuFeatures[1].querySelector('span').textContent = t.ondoku.features.volume;
        ondokuFeatures[2].querySelector('span').textContent = t.ondoku.features.graduation;
    }
    
    // 更新 Linellae
    const linellaeTitle = document.getElementById('linellae-title');
    const linellaeSubtitle = document.getElementById('linellae-subtitle');
    const linellaeDesc = document.getElementById('linellae-description');
    
    if (linellaeTitle) linellaeTitle.textContent = t.linellae.title;
    if (linellaeSubtitle) linellaeSubtitle.textContent = t.linellae.subtitle;
    if (linellaeDesc) linellaeDesc.textContent = t.linellae.description;
    
    // 更新 Linellae 特性列表
    const linellaeFeatures = document.querySelectorAll('#linellae-features li');
    if (linellaeFeatures.length >= 3) {
        linellaeFeatures[0].querySelector('span').textContent = t.linellae.features.brain;
        linellaeFeatures[1].querySelector('span').textContent = t.linellae.features.bookmark;
        linellaeFeatures[2].querySelector('span').textContent = t.linellae.features.newspaper;
    }
    
    // 更新 RecallBox
    const recallboxTitle = document.getElementById('recallbox-title');
    const recallboxSubtitle = document.getElementById('recallbox-subtitle');
    const recallboxDesc = document.getElementById('recallbox-description');
    
    if (recallboxTitle) recallboxTitle.textContent = t.recallbox.title;
    if (recallboxSubtitle) recallboxSubtitle.textContent = t.recallbox.subtitle;
    if (recallboxDesc) recallboxDesc.textContent = t.recallbox.description;
    
    // 更新 RecallBox 特性列表
    const recallboxFeatures = document.querySelectorAll('#recallbox-features li');
    if (recallboxFeatures.length >= 3) {
        recallboxFeatures[0].querySelector('span').textContent = t.recallbox.features.images;
        recallboxFeatures[1].querySelector('span').textContent = t.recallbox.features.brain;
        recallboxFeatures[2].querySelector('span').textContent = t.recallbox.features.calendar;
    }
    
    // 更新页脚
    const footerRights = document.getElementById('footer-rights');
    const footerContact = document.getElementById('footer-contact');
    const footerOndokuPrivacy = document.getElementById('footer-ondoku-privacy');
    const footerLinellaePrivacy = document.getElementById('footer-linellae-privacy');
    const footerRecallboxPrivacy = document.getElementById('footer-recallbox-privacy');
    
    if (footerRights) footerRights.textContent = t.footer.rights;
    if (footerContact) footerContact.textContent = t.footer.contact;
    if (footerOndokuPrivacy) footerOndokuPrivacy.textContent = t.footer.ondokuPrivacy;
    if (footerLinellaePrivacy) footerLinellaePrivacy.textContent = t.footer.linellaePrivacy;
    if (footerRecallboxPrivacy) footerRecallboxPrivacy.textContent = t.footer.recallboxPrivacy;
}

// 初始化
document.addEventListener('DOMContentLoaded', function() {
    const lang = getCurrentLanguage();
    document.documentElement.lang = lang;
    updatePageContent();
    
    // 语言选择器事件
    const langButtons = document.querySelectorAll('.lang-btn');
    langButtons.forEach(btn => {
        btn.addEventListener('click', function(e) {
            e.preventDefault();
            const selectedLang = this.getAttribute('data-lang');
            setLanguage(selectedLang);
            
            // 更新活动状态
            langButtons.forEach(b => b.classList.remove('active'));
            this.classList.add('active');
        });
    });
    
    // 设置当前语言按钮为活动状态
    const currentLangBtn = document.querySelector(`.lang-btn[data-lang="${lang}"]`);
    if (currentLangBtn) {
        currentLangBtn.classList.add('active');
    }
    
    // 更新语言选择器显示
    const langNames = {
        'zh': '中文',
        'en': 'English',
        'ja': '日本語'
    };
    const langCurrent = document.querySelector('.lang-current');
    if (langCurrent) {
        langCurrent.textContent = langNames[lang] || '中文';
    }
});
